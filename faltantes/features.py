"""Features del modelo de riesgo de retraso del proveedor (Olist).

Etiqueta: el vendedor (proveedor) entrega al transportista después de `shipping_limit_date`.
    retraso      = order_delivered_carrier_date > shipping_limit_date
    dias_retraso = días de diferencia (solo si hubo retraso)

Para evitar fuga de información, el historial del vendedor se calcula SOLO con pedidos
anteriores al pedido que se predice (media expandida desplazada, con suavizado bayesiano).

Uso:
    python faltantes/features.py        → data/processed/features_riesgo.parquet
"""

from __future__ import annotations

from loguru import logger
import numpy as np
import pandas as pd
import typer

from faltantes.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from faltantes.dataset import cargar_items_olist

app = typer.Typer()

# Peso del promedio global en el suavizado (equivale a "m pedidos ficticios")
M_SUAVIZADO = 10

COLUMNAS_NUM = [
    "tasa_retraso_vendedor",
    "n_previos_vendedor",
    "dias_permitidos",
    "price",
    "freight_value",
    "product_weight_g",
    "volumen_cm3",
    "n_items_pedido",
    "mes",
    "dia_semana",
]
COLUMNAS_CAT = ["seller_state", "categoria"]
FEATURES = COLUMNAS_NUM + COLUMNAS_CAT


def cargar_atributos(raw_dir=RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Atributos de producto (peso, volumen, categoría) y de vendedor (estado)."""
    productos = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    productos["volumen_cm3"] = (
        productos["product_length_cm"] * productos["product_height_cm"] * productos["product_width_cm"]
    )
    productos = productos.rename(columns={"product_category_name": "categoria"})[
        ["product_id", "categoria", "product_weight_g", "volumen_cm3"]
    ]
    vendedores = pd.read_csv(raw_dir / "olist_sellers_dataset.csv")[["seller_id", "seller_state"]]
    return productos, vendedores


def construir_entrenamiento(items: pd.DataFrame, raw_dir=RAW_DATA_DIR) -> pd.DataFrame:
    """Una fila por ítem de pedido con etiqueta y features conocidas al momento de la compra."""
    d = items.dropna(subset=["order_delivered_carrier_date"]).copy()
    d = d.sort_values("order_purchase_timestamp").reset_index(drop=True)

    dif = (d["order_delivered_carrier_date"] - d["shipping_limit_date"]).dt.total_seconds() / 86400
    d["retraso"] = (dif > 0).astype(int)
    d["dias_retraso"] = dif.clip(lower=0)

    # Historial del vendedor con pedidos ANTERIORES (shift) → sin fuga de información
    tasa_global = d["retraso"].mean()
    g = d.groupby("seller_id")["retraso"]
    previos_retraso = g.cumsum() - d["retraso"]
    d["n_previos_vendedor"] = g.cumcount()
    d["tasa_retraso_vendedor"] = (previos_retraso + M_SUAVIZADO * tasa_global) / (
        d["n_previos_vendedor"] + M_SUAVIZADO
    )

    d["dias_permitidos"] = (
        d["shipping_limit_date"] - d["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    d["n_items_pedido"] = d.groupby("order_id")["order_item_id"].transform("count")
    d["mes"] = d["order_purchase_timestamp"].dt.month
    d["dia_semana"] = d["order_purchase_timestamp"].dt.dayofweek

    productos, vendedores = cargar_atributos(raw_dir)
    d = d.merge(productos, on="product_id", how="left").merge(vendedores, on="seller_id", how="left")
    columnas = ["order_purchase_timestamp", "seller_id", "product_id", "retraso", "dias_retraso"]
    return d[columnas + FEATURES]


def estadisticas_referencia(entrenamiento: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Tablas que se guardan con el modelo para construir features al predecir.

    - vendedor: tasa de retraso con TODO el historial, nº de pedidos, días permitidos típicos,
      días de retraso cuando se retrasa (mediana suavizada) y estado.
    - producto: precio y flete medianos, peso, volumen y categoría.
    """
    tasa_global = entrenamiento["retraso"].mean()
    dias_global = entrenamiento.loc[entrenamiento["retraso"] == 1, "dias_retraso"].median()

    g = entrenamiento.groupby("seller_id")
    vendedor = pd.DataFrame(
        {
            "n_previos_vendedor": g.size(),
            "tasa_retraso_vendedor": (g["retraso"].sum() + M_SUAVIZADO * tasa_global)
            / (g.size() + M_SUAVIZADO),
            "dias_permitidos": g["dias_permitidos"].median(),
            "seller_state": g["seller_state"].first(),
        }
    )
    con_retraso = entrenamiento[entrenamiento["retraso"] == 1].groupby("seller_id")["dias_retraso"]
    n_ret = con_retraso.size().reindex(vendedor.index, fill_value=0)
    med_ret = con_retraso.median().reindex(vendedor.index).fillna(dias_global)
    # Mediana del vendedor suavizada hacia la global cuando hay pocos retrasos
    vendedor["dias_si_retraso"] = (n_ret * med_ret + M_SUAVIZADO * dias_global) / (
        n_ret + M_SUAVIZADO
    )

    gp = entrenamiento.groupby("product_id")
    producto = pd.DataFrame(
        {
            "price": gp["price"].median(),
            "freight_value": gp["freight_value"].median(),
            "product_weight_g": gp["product_weight_g"].first(),
            "volumen_cm3": gp["volumen_cm3"].first(),
            "categoria": gp["categoria"].first(),
        }
    )
    return {"vendedor": vendedor, "producto": producto, "dias_global": dias_global}


def construir_prediccion(
    faltantes: pd.DataFrame, maestro: pd.DataFrame, referencia: dict
) -> pd.DataFrame:
    """Features para una OC hipotética de cada faltante, a la fecha de la bajada.

    Devuelve las features más `seller_id` y `sin_historial` (True si el proveedor o el
    material no están en el maestro o no tienen historial: no se inventa una estimación).
    """
    m = maestro.set_index("material")[["product_id", "seller_id"]]
    d = faltantes[["material", "fecha_bajada"]].join(m, on="material")
    d = d.join(referencia["vendedor"], on="seller_id").join(referencia["producto"], on="product_id")
    fecha = pd.to_datetime(d["fecha_bajada"])
    d["mes"] = fecha.dt.month
    d["dia_semana"] = fecha.dt.dayofweek
    d["n_items_pedido"] = 1
    d["sin_historial"] = d["seller_id"].isna() | d["tasa_retraso_vendedor"].isna()
    return d


def a_matriz(df: pd.DataFrame, categorias: dict[str, list] | None = None):
    """Ordena columnas y fija las categorías (las mismas en entrenamiento y predicción)."""
    x = df[FEATURES].copy()
    categorias = categorias or {c: sorted(x[c].dropna().unique()) for c in COLUMNAS_CAT}
    for c in COLUMNAS_CAT:
        x[c] = pd.Categorical(x[c], categories=categorias[c])
    for c in COLUMNAS_NUM:
        x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
    return x, categorias


@app.command()
def main(salida: str = str(PROCESSED_DATA_DIR / "features_riesgo.parquet")):
    entrenamiento = construir_entrenamiento(cargar_items_olist())
    entrenamiento.to_parquet(salida, index=False)
    logger.success(
        f"{len(entrenamiento)} filas, tasa de retraso {entrenamiento['retraso'].mean():.1%} -> {salida}"
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    app()
