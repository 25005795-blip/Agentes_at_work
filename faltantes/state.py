"""Estado compartido que se pasan los agentes dentro del grafo LangGraph."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

Estado = Literal["ok", "rechazado", "falta_info", "escalado", "error"]


class EstadoSistema(TypedDict, total=False):
    ejecucion_id: str
    solicitud: str  # texto del usuario
    bajada: Any  # pd.DataFrame de la bajada semanal
    validacion: dict  # salida del Agente de Datos
    faltantes: Any  # pd.DataFrame
    riesgo: dict  # salida del Agente de Riesgo
    resumen: Any  # pd.DataFrame para Compras
    informe: str  # texto integrado por el Coordinador
    estado: Estado
    mensajes: Annotated[list[str], operator.add]  # avisos para la UI (se acumulan)
    aprobado: bool | None  # decisión humana
