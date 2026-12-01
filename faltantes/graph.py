"""Grafo LangGraph.

coordinador_entrada → datos → faltantes_detectar → riesgo → faltantes_priorizar → coordinador_integrar
(se detiene si el Coordinador rechaza o si el Agente de Datos reporta información faltante)
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from faltantes.agents.coordinador import nodo_entrada, nodo_integrar
from faltantes.agents.datos import nodo_datos
from faltantes.agents.faltantes_agent import nodo_detectar, nodo_priorizar
from faltantes.agents.riesgo import nodo_riesgo
from faltantes.bitacora import nueva_ejecucion
from faltantes.state import EstadoSistema


def _continuar_si_ok(estado: EstadoSistema) -> str:
    return "seguir" if estado.get("estado", "ok") == "ok" else "detener"


def construir_grafo():
    g = StateGraph(EstadoSistema)
    g.add_node("coordinador_entrada", nodo_entrada)
    g.add_node("datos", nodo_datos)
    g.add_node("faltantes_detectar", nodo_detectar)
    g.add_node("riesgo", nodo_riesgo)
    g.add_node("faltantes_priorizar", nodo_priorizar)
    g.add_node("coordinador_integrar", nodo_integrar)

    g.add_edge(START, "coordinador_entrada")
    g.add_conditional_edges(
        "coordinador_entrada", _continuar_si_ok, {"seguir": "datos", "detener": END}
    )
    g.add_conditional_edges(
        "datos", _continuar_si_ok, {"seguir": "faltantes_detectar", "detener": END}
    )
    g.add_edge("faltantes_detectar", "riesgo")
    g.add_edge("riesgo", "faltantes_priorizar")
    g.add_edge("faltantes_priorizar", "coordinador_integrar")
    g.add_edge("coordinador_integrar", END)
    return g.compile()


NOMBRES_PASOS = {
    "coordinador_entrada": "Coordinador · revisa el alcance de la solicitud",
    "datos": "Agente de Datos · valida la bajada",
    "faltantes_detectar": "Agente de Faltantes · detecta faltantes",
    "riesgo": "Agente de Riesgo · estima el retraso de proveedores",
    "faltantes_priorizar": "Agente de Faltantes · prioriza y arma el resumen",
    "coordinador_integrar": "Coordinador · integra el informe",
}


def _estado_inicial(bajada, solicitud: str) -> EstadoSistema:
    return {
        "ejecucion_id": nueva_ejecucion(),
        "solicitud": solicitud,
        "bajada": bajada,
        "mensajes": [],
    }


def ejecutar(bajada, solicitud: str = "analizar faltantes de la bajada semanal") -> EstadoSistema:
    return construir_grafo().invoke(_estado_inicial(bajada, solicitud))


def ejecutar_por_pasos(bajada, solicitud: str = "analizar faltantes de la bajada semanal"):
    """Generador para la UI: produce (nodo, actualización_del_nodo, estado_completo) por paso."""
    nodo, actualizacion = None, None
    for modo, chunk in construir_grafo().stream(
        _estado_inicial(bajada, solicitud), stream_mode=["updates", "values"]
    ):
        if modo == "updates":
            nodo, actualizacion = next(iter(chunk.items()))
        elif nodo is not None:
            yield nodo, actualizacion or {}, chunk
