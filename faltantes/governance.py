"""Gobernanza mínima: qué puede y qué no puede hacer cada agente.

El Coordinador clasifica cada solicitud (LLM con estos alcances en el prompt, o reglas de respaldo).
Si está fuera de alcance responde con el rechazo estándar. El resto de agentes solo ejecuta tools
determinísticas: su alcance lo impone el código (cada nodo solo tiene acceso a sus tools).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Alcance:
    agente: str
    permitido: list[str]
    prohibido: list[str] = field(default_factory=list)


ALCANCES: dict[str, Alcance] = {
    "coordinador": Alcance(
        agente="coordinador",
        permitido=[
            "recibir la bajada semanal y la solicitud del usuario",
            "delegar a los agentes de Datos, Faltantes y Riesgo",
            "integrar el informe y pedir aprobación humana",
        ],
        prohibido=[
            "contactar proveedores, escribir o enviar correos o mensajes a terceros",
            "calcular cifras por su cuenta",
            "responder temas ajenos al inventario y a proveedores",
        ],
    ),
    "datos": Alcance(
        agente="datos",
        permitido=["validar columnas, tipos, fechas, duplicados y nulos de la bajada"],
        prohibido=["analizar faltantes", "estimar retrasos", "modificar datos de origen"],
    ),
    "faltantes": Alcance(
        agente="faltantes",
        permitido=["identificar faltantes de stock", "priorizar por UC x días de retraso"],
        prohibido=["contactar proveedores", "validar el archivo", "entrenar modelos"],
    ),
    "riesgo": Alcance(
        agente="riesgo",
        permitido=["estimar probabilidad y días de retraso por ítem o proveedor", "explicar factores (SHAP)"],
        prohibido=["decidir compras", "contactar proveedores", "inventar datos de proveedores"],
    ),
}

MENSAJE_RECHAZO = (
    "Esta solicitud está fuera del alcance del sistema y no puedo responderla. "
    "El agente {agente} solo puede: {permitido}."
)


def rechazo(agente: str) -> dict:
    """Respuesta estándar de rechazo (se registra en la bitácora con estado 'rechazado')."""
    a = ALCANCES[agente]
    return {
        "estado": "rechazado",
        "agente": agente,
        "mensaje": MENSAJE_RECHAZO.format(agente=agente, permitido="; ".join(a.permitido)),
    }
