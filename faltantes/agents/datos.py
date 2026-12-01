"""Agente de Datos: valida la bajada y registra la calidad. No analiza faltantes."""

from __future__ import annotations

from faltantes.bitacora import con_bitacora
from faltantes.state import EstadoSistema
from faltantes.tools import validacion

AGENTE = "datos"
validar = con_bitacora(AGENTE)(validacion.validar_bajada)


def nodo_datos(estado: EstadoSistema) -> EstadoSistema:
    if estado.get("bajada") is None:
        return {
            "estado": "falta_info",
            "mensajes": ["No se cargó la bajada semanal. Súbela para continuar."],
        }
    resultado = validar(estado["bajada"], ejecucion_id=estado["ejecucion_id"])
    salida: EstadoSistema = {"validacion": resultado}
    if resultado["estado"] != "ok":
        # Se pide la corrección al usuario; no se rellenan datos.
        salida["estado"] = "falta_info"
        salida["mensajes"] = ["La bajada tiene problemas:"] + resultado["problemas"]
    return salida
