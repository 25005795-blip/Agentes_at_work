"""Agente de Riesgo de retraso: P(retraso) y días esperados con el modelo versionado + SHAP."""

from __future__ import annotations

from faltantes.bitacora import con_bitacora
from faltantes.state import EstadoSistema
from faltantes.tools import riesgo as tools_riesgo

AGENTE = "riesgo"
estimar = con_bitacora(AGENTE, usa_modelo=True)(tools_riesgo.estimar_riesgo)


def nodo_riesgo(estado: EstadoSistema) -> EstadoSistema:
    resultado = estimar(estado["faltantes"], ejecucion_id=estado["ejecucion_id"])
    salida: EstadoSistema = {"riesgo": resultado}
    if resultado["estado"] != "ok":
        # No se inventa el riesgo: se avisa y el resumen sale sin esa estimación.
        salida["mensajes"] = [f"Riesgo de retraso no disponible: {resultado['mensaje']}"]
    elif resultado.get("sin_historial"):
        salida["mensajes"] = [resultado["mensaje"]]
    return salida
