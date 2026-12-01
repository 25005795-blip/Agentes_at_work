"""Interfaz Streamlit del sistema multiagente de faltantes de stock.

Flujo: cargar la bajada → ejecutar los agentes (progreso paso a paso) → revisar el informe y el
resumen → aprobar o rechazar (decisión humana) → descargar el resumen para Compras.
El cronómetro va de la carga del archivo a la decisión humana (métrica de la línea base).

Ejecutar desde la raíz del repo:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from io import BytesIO
import time

import pandas as pd
import streamlit as st

from faltantes import bitacora, impacto, llm
from faltantes.config import LLM_MODEL, MODELO_RIESGO_PATH, MODELO_RIESGO_VERSION
from faltantes.graph import NOMBRES_PASOS, ejecutar_por_pasos
from faltantes.tools.validacion import cargar_bajada

st.set_page_config(page_title="Faltantes de stock", page_icon="📦", layout="wide")

ICONO_ESTADO = {"ok": "✅", "falta_info": "⚠️", "rechazado": "⛔", "escalado": "🙋", "error": "❌"}


# ---------------------------------------------------------------------------
# Barra lateral: estado del sistema e impacto acumulado
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _metricas_modelo(ruta: str) -> dict | None:
    from faltantes.modeling.predict import cargar_artefacto

    try:
        return cargar_artefacto(ruta)["metricas"]["modelo"]
    except FileNotFoundError:
        return None


with st.sidebar:
    st.header("Estado del sistema")
    if llm.llm_disponible():
        st.success(f"LLM: {LLM_MODEL}")
    else:
        st.warning("LLM no configurado: se usan reglas de respaldo y plantilla")
    metricas = _metricas_modelo(str(MODELO_RIESGO_PATH)) if MODELO_RIESGO_PATH.exists() else None
    if metricas:
        st.success(f"Modelo de riesgo {MODELO_RIESGO_VERSION} · AUC {metricas['roc_auc']}")
    else:
        st.warning("Modelo de riesgo no entrenado (`make train`)")

    st.divider()
    st.header("Impacto")
    ejecuciones = impacto.leer_ejecuciones()
    lb_min, lb_max = impacto.LINEA_BASE_MIN
    st.caption(f"Línea base: {lb_min}–{lb_max} min por ejecución · Meta: ≤ {impacto.META_MIN} min")
    if not ejecuciones.empty:
        st.metric(
            "Tiempo promedio con el sistema",
            f"{ejecuciones['minutos_total'].mean():.1f} min",
            delta=f"{ejecuciones['minutos_total'].mean() - lb_min:.1f} min vs. {lb_min} min",
            delta_color="inverse",
        )
        st.caption(f"{len(ejecuciones)} ejecuciones revisadas")
    else:
        st.caption("Aún no hay ejecuciones revisadas.")


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _a_excel(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    df.to_excel(buffer, index=False, sheet_name="faltantes")
    return buffer.getvalue()


def _reiniciar_resultado():
    for k in ["resultado", "pasos", "segundos_sistema", "decision"]:
        st.session_state.pop(k, None)


# ---------------------------------------------------------------------------
# 1. Carga de la bajada
# ---------------------------------------------------------------------------

st.title("📦 Faltantes de stock y riesgo de retraso de proveedores")
st.caption(
    "Sistema multiagente: Coordinador · Datos · Faltantes · Riesgo de retraso. "
    "Las cifras salen de funciones verificables; el envío a Compras lo aprueba una persona."
)

tab_analisis, tab_bitacora, tab_impacto = st.tabs(["Análisis semanal", "Bitácora", "Impacto"])

with tab_analisis:
    st.subheader("1. Cargar la bajada semanal")
    archivo = st.file_uploader("Excel o CSV de la bajada", type=["xlsx", "xls", "csv"])

    if archivo is not None:
        clave = (archivo.name, archivo.size)
        if st.session_state.get("archivo_clave") != clave:
            # Archivo nuevo: arranca el cronómetro de la ejecución
            st.session_state["archivo_clave"] = clave
            st.session_state["t0"] = time.time()
            try:
                st.session_state["bajada"] = cargar_bajada(archivo)
                st.session_state.pop("error_lectura", None)
            except Exception as e:  # noqa: BLE001
                st.session_state["bajada"] = None
                st.session_state["error_lectura"] = str(e)
            _reiniciar_resultado()

        if st.session_state.get("error_lectura"):
            st.error(f"No se pudo leer el archivo: {st.session_state['error_lectura']}")
        else:
            bajada = st.session_state["bajada"]
            st.caption(f"{archivo.name}: {len(bajada)} filas · {len(bajada.columns)} columnas")
            with st.expander("Vista previa"):
                st.dataframe(bajada.head(20), width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # 2. Ejecución de los agentes
    # -----------------------------------------------------------------------
    st.subheader("2. Ejecutar el análisis")
    solicitud = st.text_input("Solicitud", "Analiza los faltantes de la semana y prepara el resumen para Compras")
    puede_ejecutar = st.session_state.get("bajada") is not None
    if st.button("Ejecutar agentes", type="primary", disabled=not puede_ejecutar):
        _reiniciar_resultado()
        inicio = time.perf_counter()
        pasos = []
        with st.status("Ejecutando agentes…", expanded=True) as status:
            estado_final = None
            for nodo, actualizacion, estado in ejecutar_por_pasos(st.session_state["bajada"], solicitud):
                icono = ICONO_ESTADO.get(actualizacion.get("estado", "ok"), "✅")
                linea = f"{icono} {NOMBRES_PASOS.get(nodo, nodo)}"
                st.write(linea)
                pasos.append(linea)
                estado_final = estado
            estado_txt = (estado_final or {}).get("estado", "ok")
            status.update(
                label="Análisis terminado" if estado_txt == "ok" else "Ejecución detenida",
                state="complete" if estado_txt == "ok" else "error",
                expanded=False,
            )
        st.session_state["resultado"] = estado_final
        st.session_state["pasos"] = pasos
        st.session_state["segundos_sistema"] = time.perf_counter() - inicio

    # -----------------------------------------------------------------------
    # 3. Resultado
    # -----------------------------------------------------------------------
    resultado = st.session_state.get("resultado")
    if resultado:
        estado = resultado.get("estado", "ok")
        mensajes = resultado.get("mensajes", [])

        if estado == "rechazado":
            st.error("⛔ Solicitud rechazada por estar fuera del alcance del sistema.")
            for m in mensajes:
                st.write(m)
        elif estado == "escalado":
            st.info("🙋 Solicitud escalada al responsable de la tarea.")
            for m in mensajes:
                st.write(m)
        elif estado == "falta_info":
            st.warning("⚠️ Falta información: corrige la bajada y vuelve a cargarla.")
            for m in mensajes:
                st.write(f"- {m}")
        else:
            for m in mensajes:
                st.warning(m)

            resumen: pd.DataFrame = resultado["resumen"]
            st.subheader("3. Revisar el informe")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Faltantes", len(resumen))
            if "prob_retraso" in resumen.columns and resumen["prob_retraso"].notna().any():
                c2.metric("Con riesgo de retraso ≥ 30 %", int((resumen["prob_retraso"] >= 0.3).sum()))
                c3.metric("Costo esperado total", f"{resumen['costo_uc'].sum():.2f} UC")
            c4.metric("Tiempo de procesamiento", f"{st.session_state['segundos_sistema']:.1f} s")

            st.markdown(resultado.get("informe", ""))

            st.dataframe(
                resumen,
                width="stretch",
                hide_index=True,
                column_config={
                    "prob_retraso": st.column_config.ProgressColumn(
                        "P(retraso)", min_value=0, max_value=1, format="%.2f"
                    ),
                    "dias_retraso_esperado": st.column_config.NumberColumn("Días de retraso esp.", format="%.2f"),
                    "costo_uc": st.column_config.NumberColumn("Costo (UC)", format="%.2f"),
                    "cantidad_faltante": st.column_config.NumberColumn("Faltante"),
                    "fecha_compromiso_oc": st.column_config.DateColumn("Compromiso OC"),
                    "factores_riesgo": st.column_config.TextColumn("Factores (SHAP)", width="large"),
                },
            )

            # ---------------------------------------------------------------
            # 4. Decisión humana
            # ---------------------------------------------------------------
            st.subheader("4. Decisión")
            decision = st.session_state.get("decision")
            if decision is None:
                comentario = st.text_area("Comentario (opcional)", placeholder="Observaciones para Compras o motivo del rechazo")
                col_a, col_r = st.columns(2)
                for etiqueta, valor, col in [("✅ Aprobar y preparar envío", "aprobado", col_a),
                                             ("❌ Rechazar", "rechazado", col_r)]:
                    if col.button(etiqueta, width="stretch"):
                        segundos_total = time.time() - st.session_state["t0"]
                        fecha = pd.to_datetime(st.session_state["bajada"]["fecha_bajada"]).max()
                        bitacora.registrar(
                            resultado["ejecucion_id"], "humano", "revision_humana",
                            {"comentario": comentario}, valor,
                            "ok" if valor == "aprobado" else "escalado",
                            segundos_total * 1000,
                        )
                        impacto.registrar_revision(
                            resultado["ejecucion_id"], archivo.name if archivo else "",
                            fecha.date().isoformat() if pd.notna(fecha) else None,
                            len(resumen), st.session_state["segundos_sistema"],
                            segundos_total, valor, comentario,
                        )
                        st.session_state["decision"] = {"valor": valor, "minutos": segundos_total / 60}
                        st.rerun()
            else:
                minutos = decision["minutos"]
                if decision["valor"] == "aprobado":
                    st.success(f"Aprobado. Tiempo total de la ejecución: {minutos:.1f} min "
                               f"(línea base {lb_min}–{lb_max} min).")
                    st.download_button(
                        "⬇️ Descargar resumen para Compras (Excel)",
                        _a_excel(resumen),
                        file_name=f"resumen_faltantes_{resultado['ejecucion_id']}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
                    st.caption("El sistema no envía nada a proveedores: el envío a Compras lo hace la persona.")
                else:
                    st.info(f"Rechazado y registrado para revisión. Tiempo total: {minutos:.1f} min.")

        with st.expander("Bitácora de esta ejecución"):
            st.dataframe(bitacora.leer(resultado["ejecucion_id"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Bitácora completa e impacto
# ---------------------------------------------------------------------------

with tab_bitacora:
    log = bitacora.leer()
    if log.empty:
        st.caption("La bitácora está vacía.")
    else:
        agentes = st.multiselect("Agente", sorted(log["agente"].unique()))
        estados = st.multiselect("Estado", sorted(log["estado"].dropna().unique()))
        mascara = pd.Series(True, index=log.index)
        if agentes:
            mascara &= log["agente"].isin(agentes)
        if estados:
            mascara &= log["estado"].isin(estados)
        filtrada = log[mascara]
        st.dataframe(filtrada.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
        st.download_button("⬇️ Exportar bitácora (CSV)", filtrada.to_csv(index=False).encode("utf-8"),
                           file_name="bitacora.csv")

with tab_impacto:
    ejecuciones = impacto.leer_ejecuciones()
    st.caption(f"Línea base medida: {lb_min}–{lb_max} min por ejecución semanal. Meta: ≤ {impacto.META_MIN} min.")
    if ejecuciones.empty:
        st.caption("Aún no hay ejecuciones revisadas.")
    else:
        st.dataframe(ejecuciones, width="stretch", hide_index=True)
        cumplen = (ejecuciones["minutos_total"] <= impacto.META_MIN).mean()
        st.metric("Ejecuciones dentro de la meta", f"{cumplen:.0%}")
