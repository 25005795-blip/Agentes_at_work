"""Tools del Agente de Faltantes: detección y priorización."""

from __future__ import annotations

import pandas as pd

from faltantes.config import UC_POR_DIA


def detectar_faltantes(df: pd.DataFrame) -> pd.DataFrame:
    """Un material está en faltante si su posición (stock + OC abiertas) no cubre el punto de reorden.

    TODO(D3): acordar con el dueño de la tarea la regla exacta que se usa hoy en Excel
    (p. ej. stock_actual < demanda_semanal) y documentarla.
    """
    d = df.copy()
    d["posicion"] = d["stock_actual"] + d["cantidad_en_oc"].fillna(0)
    d["cantidad_faltante"] = (d["punto_reorden"] - d["posicion"]).clip(lower=0)
    return d[d["cantidad_faltante"] > 0]


def priorizar(faltantes: pd.DataFrame, dias_retraso_esperado: pd.Series | None = None) -> pd.DataFrame:
    """Ordena por costo esperado = UC por día x días de retraso esperado.

    `dias_retraso_esperado` viene del Agente de Riesgo (indexado como `faltantes`).
    Si no está disponible, se marca y se usa 0 (no se inventa un valor).
    """
    d = faltantes.copy()
    if dias_retraso_esperado is None:
        d["dias_retraso_esperado"] = pd.NA
        d["costo_uc"] = pd.NA
        d["nota"] = "sin estimación de riesgo"
        return d.sort_values("cantidad_faltante", ascending=False)
    d["dias_retraso_esperado"] = dias_retraso_esperado
    d["costo_uc"] = d["dias_retraso_esperado"] * UC_POR_DIA
    return d.sort_values(["costo_uc", "cantidad_faltante"], ascending=False)


def resumen_compras(priorizados: pd.DataFrame) -> pd.DataFrame:
    """Tabla final para Compras (la revisa y aprueba una persona antes de enviarla)."""
    cols = [
        "material",
        "descripcion",
        "proveedor",
        "cantidad_faltante",
        "fecha_compromiso_oc",
        "prob_retraso",
        "dias_retraso_esperado",
        "costo_uc",
        "factores_riesgo",
    ]
    return priorizados[[c for c in cols if c in priorizados.columns]].reset_index(drop=True)
