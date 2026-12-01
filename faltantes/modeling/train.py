"""Entrena y versiona el modelo de riesgo de retraso (XGBoost).

- Validación temporal: el 20 % más reciente de los pedidos es el conjunto de prueba.
- Se compara contra una línea base simple: la tasa histórica de retraso del vendedor.
- El modelo final se reentrena con todos los datos ANTERIORES a FECHA_CORTE.
- Prueba fuera de muestra: las 4 semanas posteriores al corte (no vistas), que son
  las mismas semanas de las bajadas de prueba (dataset.py prueba).

Uso:
    python faltantes/modeling/train.py            → models/riesgo_<version>.joblib
                                                    reports/metricas_riesgo_<version>.json
"""

from __future__ import annotations

from datetime import datetime
import json

import joblib
from loguru import logger
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import typer
from xgboost import XGBClassifier

from faltantes.config import (
    FECHA_CORTE,
    MODELO_RIESGO_VERSION,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from faltantes.features import FEATURES, a_matriz, estadisticas_referencia

app = typer.Typer()

PARAMETROS = dict(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    tree_method="hist",
    enable_categorical=True,
    eval_metric="aucpr",
    random_state=42,
)


def metricas(y, p) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def entrenar(datos: pd.DataFrame, fraccion_prueba: float = 0.2) -> tuple[dict, dict]:
    datos = datos.sort_values("order_purchase_timestamp").reset_index(drop=True)
    corte = int(len(datos) * (1 - fraccion_prueba))
    train, test = datos.iloc[:corte], datos.iloc[corte:]

    x_train, categorias = a_matriz(train)
    x_test, _ = a_matriz(test, categorias)
    modelo = XGBClassifier(**PARAMETROS)
    modelo.fit(x_train, train["retraso"])

    resultado = {
        "inicio_validacion": str(test["order_purchase_timestamp"].min()),
        "n_train": len(train),
        "n_test": len(test),
        "tasa_retraso_test": round(float(test["retraso"].mean()), 4),
        "modelo": metricas(test["retraso"], modelo.predict_proba(x_test)[:, 1]),
        "linea_base_tasa_vendedor": metricas(test["retraso"], test["tasa_retraso_vendedor"]),
    }

    # Modelo final con todos los datos
    x_todo, categorias = a_matriz(datos)
    final = XGBClassifier(**PARAMETROS).fit(x_todo, datos["retraso"])
    artefacto = {
        "modelo": final,
        "features": FEATURES,
        "categorias": categorias,
        "referencia": estadisticas_referencia(datos),
        "metricas": resultado,
        "parametros": PARAMETROS,
        "entrenado": datetime.now().isoformat(timespec="seconds"),
    }
    return artefacto, resultado


@app.command()
def main(version: str = MODELO_RIESGO_VERSION, corte: str = FECHA_CORTE, semanas_prueba: int = 4):
    datos = pd.read_parquet(PROCESSED_DATA_DIR / "features_riesgo.parquet")
    fecha = datos["order_purchase_timestamp"]
    inicio_prueba = pd.Timestamp(corte)
    fin_prueba = inicio_prueba + pd.Timedelta(weeks=semanas_prueba)
    previos = datos[fecha < inicio_prueba]
    prueba = datos[(fecha >= inicio_prueba) & (fecha < fin_prueba)]

    artefacto, resultado = entrenar(previos)
    artefacto["version"] = version
    artefacto["fecha_corte"] = corte

    # Evaluación fuera de muestra en las semanas de prueba
    x_prueba, _ = a_matriz(prueba, artefacto["categorias"])
    p_prueba = artefacto["modelo"].predict_proba(x_prueba)[:, 1]
    resultado["fecha_corte"] = corte
    resultado["prueba_fuera_de_muestra"] = {
        "periodo": f"{inicio_prueba.date()} a {(fin_prueba - pd.Timedelta(days=1)).date()}",
        "n": len(prueba),
        "tasa_retraso": round(float(prueba["retraso"].mean()), 4),
        "modelo": metricas(prueba["retraso"], p_prueba),
        "linea_base_tasa_vendedor": metricas(prueba["retraso"], prueba["tasa_retraso_vendedor"]),
    }
    artefacto["metricas"] = resultado

    MODELS_DIR.mkdir(exist_ok=True)
    ruta = MODELS_DIR / f"riesgo_{version}.joblib"
    joblib.dump(artefacto, ruta)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"metricas_riesgo_{version}.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(json.dumps(resultado, indent=2))
    logger.success(f"Modelo guardado en {ruta}")


if __name__ == "__main__":
    app()
