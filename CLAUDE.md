# Contexto del proyecto (leer primero)

Proyecto universitario, Data Science at Work, Sección A. Equipo:
- Mario Roberto Ochoa (dueño de la tarea)
- Juan Alfredo Catú Mux
- Marco Antonio García

Un sistema multiagente detecta faltantes de stock en la "bajada" semanal de inventario y estima el riesgo de retraso de los proveedores. Los datos de SAP son confidenciales, así que se usan los datos públicos de **Olist**. Responder siempre en español.

**Entregas:**
- Documento final: domingo **2026-12-06**.
- Presentación y video: semana 10. El video dura como máximo 7.5 min y deben salir los 3 integrantes.

**Requerimientos a evidenciar:**
1. Multiagente (3 o más agentes).
2. Gobernanza mínima.
3. Sin alucinaciones.
4. Bitácora.
5. Interfaz de usuario.
6. Construcción propia.

La línea base ya está medida y no se vuelve a medir: 30–60 min por ejecución, hasta 7 días de retraso en la detección y un costo de 1 UC por día de retraso. La meta es 10 min o menos.

Repositorio: https://github.com/25005795-blip/Agentes_at_work (público, rama `main`). No se suben `.env`, la bitácora, los datos crudos de Olist ni el modelo v1.

## Estado (al 2026-11-29)

El detalle está en [docs/MAPA_DE_RUTA.md](docs/MAPA_DE_RUTA.md).

- **F0–F5 ✅.** Datos, agentes, LLM, modelo de riesgo y app Streamlit.
- **F6 ✅.** La evaluación está lista (`make evaluar`, salida en `reports/evaluacion/RESUMEN.md`):
  - Faltantes del sistema vs. recálculo independiente: 8/8 bajadas coinciden.
  - Gobernanza: 13/13 con el LLM y 12/13 con el respaldo por reglas. Las reglas aceptan "poema sobre el inventario"; quedó como xfail.
  - Bajadas con errores: 4/4 dan `falta_info`.
  - Procesamiento automático: unos 6 s por bajada.
  - Riesgo en las 88 órdenes de compra de prueba: el cuartil de mayor riesgo se retrasó un 18 %, el resto un 6 %. El Brier (0.0984) es peor que una constante (0.0826), así que el modelo sirve para ordenar, no como probabilidad exacta.
  - Corridas oficiales en la app (30-nov, `bajada_prueba_01-03`): 1.72, 0.74 y 0.79 min; promedio 1.1 min, 96 % menos que 30 min. Todas aprobadas, con comentarios.
  - Estabilidad del LLM: un 30-nov escaló por error "Prioriza los faltantes por costo..."; se aclaró en el prompt que priorizar por costo es un cálculo. Batería repetida 5 veces: 65/65.
- **Notebook `notebooks/1.0-mo-construccion-agentes.ipynb` (30-nov).** Explica cómo se construyó cada agente, con sus prompts, alcances y parámetros leídos del código, una demostración sin LLM y la tabla de 11 correcciones. Para regenerarlo: `jupyter nbconvert --to notebook --execute --inplace`.
- **F7 ⬜.** Documento final con las 6 secciones y la tabla requerimiento → evidencia.
- **F8 ⬜.** Video y presentación, con el guion repartido 20/20/40/20.

## Arquitectura

**Estructura y entorno:** cookiecutter-data-science, paquete `faltantes`, Python 3.13 (anaconda base, instalado con `pip install -e .`).

**Grafo LangGraph** ([faltantes/graph.py](faltantes/graph.py)):
`coordinador_entrada → datos → faltantes_detectar → riesgo → faltantes_priorizar → coordinador_integrar`.
El grafo se detiene si el estado deja de ser `ok`, es decir, si queda en `rechazado`, `escalado` o `falta_info`.

**Agentes** ([faltantes/agents/](faltantes/agents/)): coordinador, datos, faltantes_agent y riesgo. Las tools son funciones Python determinísticas que están en [faltantes/tools/](faltantes/tools/). El LLM nunca calcula cifras.

**Regla de faltante:** `stock_actual + cantidad_en_oc < punto_reorden`. Prioridad: `costo_uc = días de retraso esperados × 1 UC`.

**LLM** ([faltantes/llm.py](faltantes/llm.py)): OpenRouter con el SDK `openai`, modelo `anthropic/claude-haiku-5.5`.
- Clasifica cada solicitud como aceptar, rechazar o escalar, con un esquema JSON estricto.
- Redacta el informe y verifica cada número con `verificar_cifras`. Si alguno falla, usa la plantilla.
- Si el LLM falla, cae a reglas y lo registra como `llm_error`.
- Las acciones prohibidas, como contactar proveedores o modificar los datos, se **rechazan**, no se escalan.

**Gobernanza:** [faltantes/governance.py](faltantes/governance.py), con `ALCANCES` y el mensaje estándar de rechazo.

**Bitácora:** [faltantes/bitacora.py](faltantes/bitacora.py). Escribe en SQLite y JSONL dentro de `logs/`, mediante el decorador `con_bitacora`.

**Modelo de riesgo:** XGBoost v2, en `models/riesgo_v2.joblib` con sus métricas en `reports/metricas_riesgo_v2.json`.
- Etiqueta: `order_delivered_carrier_date > shipping_limit_date`.
- SHAP mediante `pred_contribs`.
- Corte `FECHA_CORTE=2018-07-30`: el maestro y el modelo solo usan datos anteriores.
- En los 7,737 envíos fuera de muestra: AUC 0.696 vs. 0.659 de la línea base. El PR-AUC es un poco peor (0.188 vs. 0.195); reportarlo tal cual.
- `riesgo_v1.joblib` está obsoleto.

**Datos** (`python faltantes/dataset.py descargar | simular | prueba`):
- Bajadas de demostración: `data/processed/bajada_semana_01-04.xlsx`, de nov-2026 con consumo simulado. Casos con errores en `casos_prueba/`.
- Bajadas de prueba: `data/processed/prueba/bajada_prueba_01-04.xlsx`, con datos reales de Olist del 30-jul al 26-ago-2018. El retraso real de cada orden de compra está en `verdad_oc.csv`.

**App:** [app/streamlit_app.py](app/streamlit_app.py), se abre con `make app` o con `streamlit run app/streamlit_app.py --server.port 8599`. El flujo es cargar → ejecutar → revisar → aprobar o rechazar → descargar el Excel. El cronómetro escribe en `reports/ejecuciones_sistema.csv` ([faltantes/impacto.py](faltantes/impacto.py)).

**Configuración:** [faltantes/config.py](faltantes/config.py) más `.env`, que está en gitignore. **Nunca mostrar `OPENROUTER_API_KEY`.**

## Comandos

```bash
python -m pytest -q        # 48 passed, 1 xfailed
ruff check faltantes tests
make train                 # features + modelo
make evaluar               # F6 -> reports/evaluacion/ (usa LLM; --sin-llm para no gastar)
make app
```

## Notas de trabajo

- **Windows con consola cp1252:** no usar flechas Unicode en los logs.
- **Bash:** los heredocs con `'''` fallan. Escribir los parches de Python en el scratchpad o usar `<<'EOF'`.
- **Tests:** `conftest.py` desactiva el LLM (fixture `sin_llm`) y usa una bitácora temporal.
- **Streamlit:** si se reentrena el modelo, reiniciar el servidor, porque el artefacto queda en caché.
