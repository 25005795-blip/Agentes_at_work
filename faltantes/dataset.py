"""Datos: descarga de Olist y simulación de la bajada semanal (sustituto del Excel de SAP).

Uso:
    python faltantes/dataset.py descargar
    python faltantes/dataset.py simular --semanas 4 --top-n 200
    python faltantes/dataset.py prueba               # 4 semanas reales posteriores al corte

Salidas de `simular`:
    data/interim/maestro_materiales.csv     material ↔ product_id, proveedor ↔ seller_id, lead time
    data/processed/bajada_semana_XX.xlsx    una bajada por semana (esquema COLUMNAS_BAJADA)
    data/processed/casos_prueba/*.xlsx      bajadas con errores sembrados (Agente de Datos)
"""

from __future__ import annotations

from loguru import logger
import numpy as np
import pandas as pd
import typer

from faltantes.config import (
    COLUMNAS_BAJADA,
    FECHA_CORTE,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)

app = typer.Typer()

ARCHIVOS_OLIST = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_products_dataset.csv",
    "product_category_name_translation.csv",
]
ESTADOS_EXCLUIDOS = ["canceled", "unavailable"]


@app.command()
def descargar():
    """Descarga Olist desde Kaggle a data/raw/."""
    import shutil

    import kagglehub

    ruta = kagglehub.dataset_download("olistbr/brazilian-ecommerce")
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for nombre in ARCHIVOS_OLIST:
        shutil.copy(f"{ruta}/{nombre}", RAW_DATA_DIR / nombre)
    logger.success(f"Olist copiado a {RAW_DATA_DIR}")


def cargar_items_olist(raw_dir=RAW_DATA_DIR) -> pd.DataFrame:
    """Une order_items + orders (fechas) y filtra pedidos cancelados/no disponibles."""
    ordenes = pd.read_csv(
        raw_dir / "olist_orders_dataset.csv",
        parse_dates=["order_purchase_timestamp", "order_delivered_carrier_date"],
    )
    items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv", parse_dates=["shipping_limit_date"])
    ordenes = ordenes[~ordenes["order_status"].isin(ESTADOS_EXCLUIDOS)]
    return items.merge(ordenes, on="order_id", how="inner")


def construir_maestro(items: pd.DataFrame, raw_dir=RAW_DATA_DIR, top_n: int = 200) -> pd.DataFrame:
    """Top-N productos por unidades vendidas, con su proveedor principal y lead time.

    - demanda_semanal: unidades promedio por semana en el periodo activo del producto.
    - proveedor: el vendedor (seller_id) que más unidades vendió del producto.
    - lead_time_dias: mediana de días entre compra y entrega al transportista de ese vendedor.
    """
    unidades = items.groupby("product_id").size().sort_values(ascending=False).head(top_n)
    top = items[items["product_id"].isin(unidades.index)]

    semanas_activas = top.groupby("product_id")["order_purchase_timestamp"].agg(
        lambda s: max((s.max() - s.min()).days / 7, 1)
    )
    demanda = np.ceil(unidades / semanas_activas).astype(int).rename("demanda_semanal")

    vendedor_principal = (
        top.groupby(["product_id", "seller_id"]).size().reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates("product_id")
        .set_index("product_id")["seller_id"]
    )

    dias_despacho = (
        items["order_delivered_carrier_date"] - items["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    lead_time = (
        dias_despacho.groupby(items["seller_id"]).median().clip(lower=1, upper=30).round().fillna(7)
    )

    productos = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    traduccion = pd.read_csv(raw_dir / "product_category_name_translation.csv")
    categorias = productos.merge(traduccion, on="product_category_name", how="left").set_index(
        "product_id"
    )["product_category_name_english"]

    maestro = pd.DataFrame({"product_id": unidades.index}).reset_index(drop=True)
    maestro["material"] = [f"MAT-{i:04d}" for i in range(1, len(maestro) + 1)]
    maestro["descripcion"] = (
        maestro["product_id"].map(categorias).fillna("sin_categoria").str.replace("_", " ")
        + " "
        + maestro["material"].str[-4:]
    )
    maestro["seller_id"] = maestro["product_id"].map(vendedor_principal)
    codigos = {s: f"PRV-{i:03d}" for i, s in enumerate(maestro["seller_id"].unique(), start=1)}
    maestro["proveedor"] = maestro["seller_id"].map(codigos)
    maestro["demanda_semanal"] = maestro["product_id"].map(demanda)
    maestro["lead_time_dias"] = maestro["seller_id"].map(lead_time).astype(int)
    # Punto de reorden = demanda durante el lead time + stock de seguridad (media semana)
    maestro["punto_reorden"] = np.ceil(
        maestro["demanda_semanal"] / 7 * maestro["lead_time_dias"] + 0.5 * maestro["demanda_semanal"]
    ).astype(int)
    return maestro


def simular_bajadas(
    maestro: pd.DataFrame,
    semanas: int,
    inicio: str,
    semilla: int,
    prob_faltante: float = 0.25,
    consumo_real: np.ndarray | None = None,
    retraso_real: np.ndarray | None = None,
    verdad: list | None = None,
) -> list[pd.DataFrame]:
    """Genera una bajada por semana con stock y órdenes de compra (OC).

    El stock evoluciona semana a semana: stock + llegadas de OC − consumo.
    Cuando la posición baja del punto de reorden, se abre una OC con probabilidad 0.7.
    La bajada muestra la fecha de COMPROMISO de la OC; la llegada real puede retrasarse.

    Modo simulado (por defecto): consumo Poisson(demanda) y 10 % de OC con 7 días de retraso.
    Modo prueba: `consumo_real[k, i]` = unidades vendidas en Olist en la semana k, y
    `retraso_real[k, i]` = días de retraso reales del proveedor esa semana (NaN = sin datos).
    Si se pasa `verdad`, se agrega un registro por cada OC abierta con su retraso real.
    """
    rng = np.random.default_rng(semilla)
    n = len(maestro)
    rop = maestro["punto_reorden"].to_numpy()
    dem = maestro["demanda_semanal"].to_numpy()
    lt = maestro["lead_time_dias"].to_numpy().astype("timedelta64[D]")
    nat = np.datetime64("NaT")

    # Stock inicial: una fracción de materiales arranca por debajo del punto de reorden
    bajo = rng.random(n) < prob_faltante
    stock = np.where(bajo, rng.uniform(0, 0.8, n) * rop, rng.uniform(1.0, 2.5, n) * rop).round()
    oc = np.zeros(n)
    compromiso = np.full(n, nat, dtype="datetime64[D]")
    llegada_real = np.full(n, nat, dtype="datetime64[D]")

    bajadas = []
    for k in range(semanas):
        fecha = np.datetime64(inicio, "D") + 7 * k
        # Llegan las OC cuya fecha real de llegada ya pasó
        llega = (oc > 0) & (llegada_real <= fecha)
        stock = stock + np.where(llega, oc, 0)
        oc = np.where(llega, 0, oc)

        # Abrir OC cuando la posición no cubre el punto de reorden
        abrir = (stock + oc < rop) & (oc == 0) & (rng.random(n) < 0.7)
        if retraso_real is not None:
            dias = retraso_real[k]
            dias_sim = np.nan_to_num(dias, nan=0.0)
        else:
            dias = np.where(rng.random(n) < 0.1, 7.0, 0.0)
            dias_sim = dias
        oc = np.where(abrir, np.ceil(rop * 1.5 - stock).clip(min=dem), oc)
        compromiso = np.where(abrir, fecha + lt, compromiso)
        llegada_real = np.where(
            abrir, compromiso + np.ceil(dias_sim).astype("timedelta64[D]"), llegada_real
        )
        compromiso = np.where(oc == 0, nat, compromiso)
        llegada_real = np.where(oc == 0, nat, llegada_real)

        if verdad is not None:
            fuente_ok = "olist_real" if retraso_real is not None else "simulado"
            for i in np.flatnonzero(abrir):
                sin_dato = bool(np.isnan(dias[i]))
                verdad.append(
                    {
                        "semana": k + 1,
                        "fecha_bajada": pd.Timestamp(fecha).date(),
                        "material": maestro["material"].iat[i],
                        "proveedor": maestro["proveedor"].iat[i],
                        "fecha_compromiso_oc": pd.Timestamp(compromiso[i]).date(),
                        "retraso_real_dias": None if sin_dato else round(float(dias[i]), 2),
                        "retraso_real": None if sin_dato else bool(dias[i] > 0),
                        "fuente": "sin_datos" if sin_dato else fuente_ok,
                    }
                )

        bajadas.append(
            pd.DataFrame(
                {
                    "material": maestro["material"],
                    "descripcion": maestro["descripcion"],
                    "proveedor": maestro["proveedor"],
                    "stock_actual": stock.astype(int),
                    "demanda_semanal": dem,
                    "punto_reorden": rop,
                    "cantidad_en_oc": oc.astype(int),
                    "fecha_compromiso_oc": pd.to_datetime(compromiso),
                    "fecha_bajada": pd.Timestamp(fecha),
                }
            )[COLUMNAS_BAJADA]
        )

        consumo = consumo_real[k] if consumo_real is not None else rng.poisson(dem)
        stock = (stock - consumo).clip(min=0)
    return bajadas


def datos_reales_semanales(
    items: pd.DataFrame, maestro: pd.DataFrame, inicio: str, semanas: int, semilla: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """Consumo real por material y retraso real por proveedor en cada semana de prueba (Olist).

    - consumo[k, i]: unidades del producto vendidas en la semana k.
    - retraso[k, i]: días de retraso (>= 0) de UN envío real del proveedor del material en la
      semana k, elegido al azar (semilla fija): cada OC equivale a un envío. NaN si el proveedor
      no despachó nada esa semana.
    """
    d = items.dropna(subset=["order_delivered_carrier_date"]).copy()
    dif = (d["order_delivered_carrier_date"] - d["shipping_limit_date"]).dt.total_seconds() / 86400
    d["dif"] = dif.clip(lower=0)
    n = len(maestro)
    consumo = np.zeros((semanas, n))
    retraso = np.full((semanas, n), np.nan)
    for k in range(semanas):
        desde = pd.Timestamp(inicio) + pd.Timedelta(days=7 * k)
        hasta = desde + pd.Timedelta(days=7)
        compra = items["order_purchase_timestamp"]
        unidades = items[(compra >= desde) & (compra < hasta)].groupby("product_id").size()
        consumo[k] = maestro["product_id"].map(unidades).fillna(0).to_numpy()
        compra_d = d["order_purchase_timestamp"]
        envios = d[(compra_d >= desde) & (compra_d < hasta)]
        un_envio = envios.groupby("seller_id").sample(n=1, random_state=semilla + k)
        retraso[k] = maestro["seller_id"].map(un_envio.set_index("seller_id")["dif"]).to_numpy(dtype=float)
    return consumo, retraso


def sembrar_errores(bajada: pd.DataFrame, semilla: int) -> dict[str, pd.DataFrame]:
    """Versiones con errores para los casos de prueba del Agente de Datos."""
    rng = np.random.default_rng(semilla)
    casos = {}

    nulos = bajada.copy()
    nulos.loc[rng.choice(len(nulos), 3, replace=False), "stock_actual"] = np.nan
    casos["nulos_stock"] = nulos

    dup = pd.concat([bajada, bajada.sample(2, random_state=semilla)], ignore_index=True)
    casos["duplicados"] = dup

    fechas = bajada.copy().astype({"fecha_bajada": object})
    fechas.loc[0, "fecha_bajada"] = "31/02/2026"
    casos["fecha_invalida"] = fechas

    casos["sin_punto_reorden"] = bajada.drop(columns=["punto_reorden"])
    return casos


def _guardar_bajadas(bajadas: list[pd.DataFrame], carpeta, prefijo: str) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(bajadas, start=1):
        ruta = carpeta / f"{prefijo}_{k:02d}.xlsx"
        b.to_excel(ruta, index=False)
        en_faltante = int((b["stock_actual"] + b["cantidad_en_oc"] < b["punto_reorden"]).sum())
        logger.info(f"{ruta.name}: {len(b)} filas, {en_faltante} en faltante")


def _maestro_pre_corte(items: pd.DataFrame, top_n: int, corte: str) -> pd.DataFrame:
    """El maestro se construye SOLO con pedidos anteriores al corte (no ve las semanas de prueba)."""
    previos = items[items["order_purchase_timestamp"] < pd.Timestamp(corte)]
    maestro = construir_maestro(previos, top_n=top_n)
    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    maestro.to_csv(INTERIM_DATA_DIR / "maestro_materiales.csv", index=False)
    logger.info(
        f"Maestro (pedidos < {corte}): {len(maestro)} materiales, "
        f"{maestro['proveedor'].nunique()} proveedores"
    )
    return maestro


@app.command()
def simular(
    semanas: int = 4,
    top_n: int = 200,
    inicio: str = "2026-11-02",
    semilla: int = 42,
    con_errores: bool = True,
    corte: str = FECHA_CORTE,
):
    """Bajadas de demostración (consumo simulado) en data/processed/."""
    maestro = _maestro_pre_corte(cargar_items_olist(), top_n, corte)
    bajadas = simular_bajadas(maestro, semanas, inicio, semilla)
    _guardar_bajadas(bajadas, PROCESSED_DATA_DIR, "bajada_semana")

    if con_errores:
        carpeta = PROCESSED_DATA_DIR / "casos_prueba"
        carpeta.mkdir(exist_ok=True)
        for nombre, df in sembrar_errores(bajadas[-1], semilla).items():
            df.to_excel(carpeta / f"bajada_{nombre}.xlsx", index=False)
        logger.info(f"Casos de prueba en {carpeta}")
    logger.success("Simulación terminada")


@app.command()
def prueba(semanas: int = 4, top_n: int = 200, semilla: int = 7, corte: str = FECHA_CORTE):
    """Bajadas de PRUEBA con datos reales de Olist posteriores al corte (no vistos por el modelo).

    Salidas en data/processed/prueba/:
        bajada_prueba_XX.xlsx   bajadas con fechas reales de 2018
        verdad_oc.csv           retraso real de cada OC abierta (para evaluar al Agente de Riesgo)
        consumo_real.csv        unidades vendidas por material y semana
    """
    items = cargar_items_olist()
    maestro = _maestro_pre_corte(items, top_n, corte)
    consumo, retraso = datos_reales_semanales(items, maestro, corte, semanas, semilla)

    verdad: list = []
    bajadas = simular_bajadas(
        maestro, semanas, corte, semilla, consumo_real=consumo, retraso_real=retraso, verdad=verdad
    )
    carpeta = PROCESSED_DATA_DIR / "prueba"
    _guardar_bajadas(bajadas, carpeta, "bajada_prueba")

    v = pd.DataFrame(verdad)
    v.to_csv(carpeta / "verdad_oc.csv", index=False)
    pd.DataFrame(
        consumo.T.astype(int),
        index=maestro["material"],
        columns=[f"semana_{k:02d}" for k in range(1, semanas + 1)],
    ).to_csv(carpeta / "consumo_real.csv")
    con_dato = v[v["fuente"] == "olist_real"]
    logger.info(
        f"{len(v)} OC abiertas; {len(con_dato)} con retraso real observado "
        f"({con_dato['retraso_real'].astype(float).mean():.0%} retrasadas)"
    )
    logger.success(f"Bajadas de prueba en {carpeta}")


if __name__ == "__main__":
    app()
