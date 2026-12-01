"""Predicción con el modelo de riesgo versionado + explicación por contribuciones SHAP.

Las contribuciones SHAP se obtienen con TreeSHAP nativo de XGBoost (`pred_contribs=True`),
equivalente a `shap.TreeExplainer`, sin dependencia adicional.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from faltantes.features import a_matriz

NOMBRES_FACTORES = {
    "tasa_retraso_vendedor": "historial de retrasos del proveedor",
    "n_previos_vendedor": "volumen histórico del proveedor",
    "dias_permitidos": "días permitidos para despachar",
    "price": "precio del producto",
    "freight_value": "costo de flete",
    "product_weight_g": "peso del producto",
    "volumen_cm3": "volumen del producto",
    "n_items_pedido": "ítems en el pedido",
    "mes": "mes del año",
    "dia_semana": "día de la semana",
    "seller_state": "estado del proveedor",
    "categoria": "categoría del producto",
}


@lru_cache(maxsize=4)
def cargar_artefacto(ruta: str | Path) -> dict:
    return joblib.load(ruta)


def predecir(artefacto: dict, df: pd.DataFrame, top_factores: int = 3) -> pd.DataFrame:
    """Devuelve prob_retraso, dias_retraso_esperado y los factores que más suben el riesgo."""
    x, _ = a_matriz(df, artefacto["categorias"])
    modelo = artefacto["modelo"]
    prob = modelo.predict_proba(x)[:, 1]

    contrib = modelo.get_booster().predict(xgb.DMatrix(x, enable_categorical=True), pred_contribs=True)
    contrib = pd.DataFrame(contrib[:, :-1], columns=artefacto["features"], index=df.index)

    def factores(fila: pd.Series) -> str:
        suben = fila[fila > 0].sort_values(ascending=False).head(top_factores)
        return "; ".join(f"{NOMBRES_FACTORES.get(k, k)} (+{v:.2f})" for k, v in suben.items())

    # Días esperados = P(retraso) × días típicos de retraso del proveedor cuando se retrasa
    ref = artefacto["referencia"]
    dias_si = df["seller_id"].map(ref["vendedor"]["dias_si_retraso"]).fillna(ref["dias_global"])
    return pd.DataFrame(
        {
            "prob_retraso": np.round(prob, 4),
            "dias_retraso_esperado": np.round(prob * dias_si.to_numpy(), 2),
            "factores_riesgo": contrib.apply(factores, axis=1),
        },
        index=df.index,
    )
