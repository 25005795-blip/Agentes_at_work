"""Agente de Faltantes: identifica, prioriza y prepara el resumen para Compras.

No contacta proveedores ni valida el archivo.
"""

from __future__ import annotations

from faltantes.bitacora import con_bitacora
from faltantes.state import EstadoSistema
from faltantes.tools import faltantes as tools_faltantes

AGENTE = "faltantes"
detectar = con_bitacora(AGENTE)(tools_faltantes.detectar_faltantes)
priorizar = con_bitacora(AGENTE)(tools_faltantes.priorizar)
resumen = con_bitacora(AGENTE)(tools_faltantes.resumen_compras)


def nodo_detectar(estado: EstadoSistema) -> EstadoSistema:
    return {"faltantes": detectar(estado["bajada"], ejecucion_id=estado["ejecucion_id"])}


def nodo_priorizar(estado: EstadoSistema) -> EstadoSistema:
    eid = estado["ejecucion_id"]
    riesgo = estado.get("riesgo", {})
    faltantes = estado["faltantes"].copy()
    dias = None
    if riesgo.get("estado") == "ok":
        dias = riesgo["dias_retraso_esperado"]
        faltantes["prob_retraso"] = riesgo["prob_retraso"]
        faltantes["factores_riesgo"] = riesgo["factores_riesgo"]
    priorizados = priorizar(faltantes, dias, ejecucion_id=eid)
    return {"resumen": resumen(priorizados, ejecucion_id=eid)}
