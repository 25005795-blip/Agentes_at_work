"""Tools del Agente de Datos: validación de la bajada semanal."""

from __future__ import annotations

import pandas as pd

from faltantes.config import COLUMNAS_BAJADA

COLUMNAS_NUMERICAS = ["stock_actual", "demanda_semanal", "punto_reorden", "cantidad_en_oc"]
COLUMNAS_FECHA = ["fecha_compromiso_oc", "fecha_bajada"]


def cargar_bajada(origen) -> pd.DataFrame:
    """Lee el Excel/CSV de la bajada semanal (ruta o archivo subido en Streamlit)."""
    nombre = str(getattr(origen, "name", origen)).lower()
    return pd.read_csv(origen) if nombre.endswith(".csv") else pd.read_excel(origen)


def validar_bajada(df: pd.DataFrame) -> dict:
    """Revisa columnas, tipos, fechas, duplicados y nulos.

    Devuelve estado 'ok' o 'falta_info' con la lista de problemas encontrados
    (nunca corrige ni rellena datos por su cuenta).
    """
    problemas: list[str] = []

    faltan = [c for c in COLUMNAS_BAJADA if c not in df.columns]
    if faltan:
        problemas.append(f"Faltan columnas: {faltan}")

    presentes_num = [c for c in COLUMNAS_NUMERICAS if c in df.columns]
    for c in presentes_num:
        no_num = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
        if no_num.any():
            problemas.append(f"'{c}' tiene {int(no_num.sum())} valores no numéricos")

    for c in [c for c in COLUMNAS_FECHA if c in df.columns]:
        malas = pd.to_datetime(df[c], errors="coerce", format="mixed").isna() & df[c].notna()
        if malas.any():
            problemas.append(f"'{c}' tiene {int(malas.sum())} fechas inválidas")

    # La fecha de compromiso solo es obligatoria si hay una OC abierta
    obligatorias = [c for c in df.columns if c != "fecha_compromiso_oc"]
    nulos = {c: int(n) for c, n in df[obligatorias].isna().sum().items() if n > 0}
    if nulos:
        problemas.append(f"Valores nulos por columna: {nulos}")

    if {"fecha_compromiso_oc", "cantidad_en_oc"} <= set(df.columns):
        oc_sin_fecha = (pd.to_numeric(df["cantidad_en_oc"], errors="coerce") > 0) & df[
            "fecha_compromiso_oc"
        ].isna()
        if oc_sin_fecha.any():
            problemas.append(f"{int(oc_sin_fecha.sum())} OC abiertas sin fecha de compromiso")

    if "material" in df.columns:
        dup = int(df["material"].duplicated().sum())
        if dup:
            problemas.append(f"{dup} materiales duplicados")

    return {
        "estado": "ok" if not problemas else "falta_info",
        "filas": len(df),
        "problemas": problemas,
    }
