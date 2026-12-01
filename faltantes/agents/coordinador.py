"""Coordinador: recibe la solicitud, revisa alcance, delega, integra y pide aprobación humana.

- Alcance: Claude clasifica la solicitud (aceptar / rechazar / escalar); respaldo por reglas.
- Informe: Claude redacta solo con las cifras de las tools; cada número se verifica.
"""

from __future__ import annotations

import pandas as pd

from faltantes import llm
from faltantes.bitacora import registrar
from faltantes.governance import rechazo
from faltantes.state import EstadoSistema

AGENTE = "coordinador"
TOP_INFORME = 10


def nodo_entrada(estado: EstadoSistema) -> EstadoSistema:
    solicitud = estado.get("solicitud") or "analizar faltantes de la bajada semanal"
    eid = estado["ejecucion_id"]
    clasificacion = llm.clasificar_solicitud(solicitud, eid)

    if clasificacion["decision"] == "rechazar":
        r = rechazo(AGENTE)
        r["motivo"] = clasificacion["motivo"]
        registrar(eid, AGENTE, None, solicitud, r, "rechazado")
        return {"estado": "rechazado", "mensajes": [f"{r['mensaje']} Motivo: {clasificacion['motivo']}"]}

    if clasificacion["decision"] == "escalar":
        mensaje = (
            "Esta solicitud requiere la decisión de una persona y se escaló al responsable "
            f"de la tarea. Motivo: {clasificacion['motivo']}"
        )
        registrar(eid, AGENTE, None, solicitud, mensaje, "escalado")
        return {"estado": "escalado", "mensajes": [mensaje]}

    registrar(eid, AGENTE, None, solicitud, "delegado al agente de datos", "ok")
    return {"estado": "ok"}


def _datos_para_informe(estado: EstadoSistema) -> dict:
    """Solo cifras que ya calcularon las tools (el LLM no recibe nada más)."""
    resumen: pd.DataFrame = estado["resumen"]
    riesgo = estado.get("riesgo", {})
    avisos = []
    if riesgo.get("estado") != "ok":
        avisos.append("La estimación de riesgo de retraso no está disponible esta semana.")
    elif riesgo.get("sin_historial"):
        avisos.append(f"Sin historial de proveedor para: {', '.join(riesgo['sin_historial'])}.")

    columnas = ["material", "proveedor", "cantidad_faltante", "prob_retraso",
                "dias_retraso_esperado", "costo_uc"]
    top = resumen[[c for c in columnas if c in resumen.columns]].head(TOP_INFORME).copy()
    # Cifras ya listas para mostrar (2 decimales): el LLM no tiene que redondear nada
    for c in ["prob_retraso", "dias_retraso_esperado", "costo_uc"]:
        if c in top.columns:
            top[c] = pd.to_numeric(top[c], errors="coerce").round(2)
    top = top.astype(object).where(top.notna(), None)
    fecha = pd.to_datetime(estado["bajada"]["fecha_bajada"]).max()
    return {
        "fecha_bajada": fecha.date().isoformat() if pd.notna(fecha) else None,
        "total_faltantes": int(len(resumen)),
        "top_faltantes": top.to_dict("records"),
        "avisos": avisos,
    }


def nodo_integrar(estado: EstadoSistema) -> EstadoSistema:
    datos = _datos_para_informe(estado)
    informe = llm.redactar_informe(datos, estado["ejecucion_id"])
    salida: EstadoSistema = {"informe": informe["texto"], "aprobado": None}
    if informe["cifras_no_verificadas"]:
        salida["mensajes"] = [
            "El borrador del LLM contenía cifras que no salen de los datos "
            f"({informe['cifras_no_verificadas']}); se usó el informe de plantilla."
        ]
    return salida
