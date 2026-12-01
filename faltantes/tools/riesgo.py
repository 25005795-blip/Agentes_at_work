"""Tools del Agente de Riesgo de retraso: usa el modelo versionado en models/."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from faltantes.config import INTERIM_DATA_DIR, MODELO_RIESGO_PATH, MODELO_RIESGO_VERSION

MAESTRO_PATH = INTERIM_DATA_DIR / "maestro_materiales.csv"


def modelo_disponible() -> bool:
    return MODELO_RIESGO_PATH.exists()


@lru_cache(maxsize=1)
def _maestro() -> pd.DataFrame:
    return pd.read_csv(MAESTRO_PATH)


def estimar_riesgo(faltantes: pd.DataFrame) -> dict:
    """Probabilidad de retraso, días esperados y factores SHAP por faltante.

    - Si el modelo o el maestro no existen → estado 'falta_info' (no se inventa nada).
    - Si un material/proveedor no tiene historial → esa fila queda sin estimación y se reporta.
    """
    if not modelo_disponible():
        return {
            "estado": "falta_info",
            "mensaje": f"No existe el modelo {MODELO_RIESGO_PATH.name}; ejecutar `make train`.",
            "version_modelo": MODELO_RIESGO_VERSION,
        }
    if not MAESTRO_PATH.exists():
        return {
            "estado": "falta_info",
            "mensaje": "No existe el maestro de materiales; ejecutar `python faltantes/dataset.py simular`.",
            "version_modelo": MODELO_RIESGO_VERSION,
        }
    if faltantes.empty:
        return {"estado": "ok", "dias_retraso_esperado": pd.Series(dtype=float), "detalle": [],
                "sin_historial": [], "version_modelo": MODELO_RIESGO_VERSION}

    from faltantes.features import construir_prediccion
    from faltantes.modeling.predict import cargar_artefacto, predecir

    artefacto = cargar_artefacto(str(MODELO_RIESGO_PATH))
    x = construir_prediccion(faltantes, _maestro(), artefacto["referencia"])
    con_hist = x[~x["sin_historial"]]
    pred = predecir(artefacto, con_hist) if len(con_hist) else pd.DataFrame(
        columns=["prob_retraso", "dias_retraso_esperado", "factores_riesgo"]
    )
    pred = pred.reindex(faltantes.index)  # filas sin historial quedan en NaN

    sin_historial = faltantes.loc[x["sin_historial"], "material"].tolist()
    detalle = pd.concat([faltantes[["material", "proveedor"]], pred], axis=1)
    return {
        "estado": "ok",
        "dias_retraso_esperado": pred["dias_retraso_esperado"].astype(float),
        "prob_retraso": pred["prob_retraso"].astype(float),
        "factores_riesgo": pred["factores_riesgo"],
        "detalle": detalle.to_dict("records"),
        "sin_historial": sin_historial,
        "mensaje": (
            f"Sin historial para {len(sin_historial)} material(es): {sin_historial}; "
            "quedan sin estimación de retraso." if sin_historial else ""
        ),
        "version_modelo": artefacto.get("version", MODELO_RIESGO_VERSION),
    }
