# Mapa de ruta — Sistema multiagente de faltantes de stock y riesgo de retraso de proveedores

Curso: Data Science at Work · Sección A · Dueño de la tarea: Mario Ochoa
Equipo: Juan Alfredo Catú Mux · Mario Roberto Ochoa · Marco Antonio García

---

## 0. Entregables

| Entregable | Contenido | Puntos |
|---|---|---|
| Propuesta | Entregada | 15 |
| **Documento final** | Arquitectura, evidencia de los 6 requerimientos, extracto de bitácora, impacto antes/después, riesgos y adopción, uso de IA | 22 |
| **Presentación + enlace a video** | 3 integrantes → **máx. 7.5 min**; caso normal + caso de rechazo/escalamiento | 15 |

Prioridad de construcción (de la propuesta): **Datos → Faltantes → Riesgo de retraso → Coordinador/UI**.
El Coordinador y la UI se arman en versión mínima desde la Fase 1 para tener siempre un flujo de punta a punta.

### Línea base (ya medida, se mantiene sin cambios)

| Medida | Valor |
|---|---|
| Tiempo por ejecución semanal | 30 min a 1 h (según nº de faltantes) |
| Retraso en la detección | Insumos con retraso de hasta una semana (bajada semanal) |
| Costo del retraso | 1 UC por día de retraso (unidad relativa) |

### Pendientes heredados de la propuesta

- [ ] Fijar las metas entre corchetes: detección en **[2] días** con bajada **[3] veces/semana**.
- [ ] Nombres de los agentes en el diagrama = nombres en el código y en la app.
- [ ] Confirmar con el dueño de la tarea la regla de faltante que se usa hoy en Excel.

---

## 1. Arquitectura objetivo

```
Usuario (Streamlit) ──carga Excel──▶ Coordinador (LangGraph)
                                        │
           ┌────────────────────────────┼────────────────────────────┐
           ▼                            ▼                            ▼
   Agente de Datos             Agente de Faltantes          Agente de Riesgo de retraso
   valida columnas, fechas,    detecta faltantes, prioriza  P(retraso) y días esperados por
   duplicados, nulos           por UC × días de retraso     ítem/proveedor (XGBoost + SHAP)
   (pandas)                    (pandas)                     (modelo versionado .joblib)
           └────────────────────────────┼────────────────────────────┘
                                        ▼
                     Coordinador integra el informe → Persona aprueba / rechaza
                                        ▼
                          Resumen para Compras (Excel/CSV)

   Transversal: Bitácora SQLite/JSONL (hora, agente, entrada, herramienta, salida, versión de modelo, estado)
```

Regla de diseño: **las cifras salen solo de funciones Python** (tools). El LLM orquesta y redacta; nunca calcula.

### Datos

- **Olist** (Kaggle): `orders`, `order_items`, `sellers`, `products`.
  - *Proveedor* = `seller_id`.
  - *Retraso de proveedor* = `order_delivered_carrier_date − shipping_limit_date` (días > 0 = retraso).
- **Bajada semanal simulada** (sustituto del Excel de SAP): top-N productos con mayor demanda en Olist →
  `material, descripcion, proveedor, stock_actual, demanda_semanal, punto_reorden, cantidad_en_oc,
  fecha_compromiso_oc, fecha_bajada`. Se generan varias semanas y una versión con errores sembrados
  (nulos, duplicados, fechas inválidas) para los casos de prueba.
- **Semanas de prueba (datos no vistos):** corte en `2018-07-30`. Maestro y modelo usan solo pedidos
  anteriores; las bajadas `data/processed/prueba/` (30-jul a 26-ago-2018) usan consumo real y retrasos
  reales de Olist, y `verdad_oc.csv` permite evaluar al Agente de Riesgo fuera de muestra.

---

## 2. Fases de construcción

| Fase | Objetivo | Entregable verificable | Estado |
|---|---|---|---|
| **F0 · Arranque** | Repo, entorno, `.env`, reparto de tareas | Estructura cookiecutter, tests base en verde | ✅ |
| **F1 · Datos** | Olist + simulación de la bajada + Agente de Datos | `dataset.py` genera bajadas en `data/processed/`; `validar_bajada()` con tests | ✅ |
| **F2 · Faltantes** | Detección, priorización (UC × días) y resumen para Compras | `detectar_faltantes()`, `priorizar()`, `resumen_compras()` con tests | ✅ |
| **F3 · Riesgo de retraso** | Modelo sobre Olist | `features.py`, `train.py` (XGBoost, validación temporal), `models/riesgo_vX.joblib`, SHAP; `estimar_riesgo()` | ✅ |
| **F4 · Coordinador y gobernanza** | Grafo completo de 4 agentes con Claude vía OpenRouter | Clasificación aceptar / rechazar / escalar (Claude + reglas de respaldo), informe redactado solo con cifras de tools y verificación de cada número | ✅ |
| **F5 · Interfaz** | Streamlit de punta a punta | Carga, progreso por agente, alertas, aprobar/rechazar, descarga Excel, bitácora visible, cronómetro carga → decisión (`reports/ejecuciones_sistema.csv`) | ✅ |
| **F6 · Evaluación e impacto** | Evidencia de los 6 requerimientos | Batería de casos de prueba, ejecuciones con el sistema cronometradas, comparación automático vs. manual → `reports/evaluacion/` (`python faltantes/evaluacion.py`), extracto de bitácora | 🟡 evaluación automática lista; las 3 corridas del 29-nov fueron de prueba, faltan las cronometradas oficiales |
| **F7 · Documento final** | Redacción | Documento con las 6 secciones y la tabla de evidencia | |
| **F8 · Video y presentación** | Demo | Guion 20/20/40/20, ≤7.5 min, los 3 integrantes, enlace con permiso de visualización | |

### Corte de alcance si el tiempo no alcanza (en este orden)

1. SHAP → importancia de variables del modelo.
2. XGBoost → regresión logística / promedio histórico de retraso por proveedor.
3. Envío a Compras → solo descarga del resumen; el envío lo hace la persona.

**No se recorta**: 3+ agentes, rechazo, escalamiento, bitácora, UI, medición de impacto.

---

## 3. Reparto sugerido

| Integrante | Responsable de | Apoya en |
|---|---|---|
| **Mario Ochoa** (dueño de la tarea) | Simulación de la bajada, Agente de Datos, Agente de Faltantes, medición de impacto | Documento final (problema e impacto) |
| **Juan Alfredo Catú** | Agente de Riesgo: features, entrenamiento, versión del modelo, SHAP | Casos de prueba del modelo |
| **Marco Antonio García** | Coordinador (LangGraph), gobernanza, bitácora, Streamlit | Video y demo |

Construcción propia: cada quien revisa un módulo ajeno y debe poder explicarlo en el video.

---

## 4. Requerimiento → implementación → evidencia → ubicación

| Requerimiento | Implementación | Evidencia para el documento | Ubicación |
|---|---|---|---|
| Multiagente (≥3) | 4 nodos LangGraph con tools y salidas propias | Diagrama + extracto de bitácora con los 4 agentes en una ejecución | `agents/`, `graph.py` |
| Gobernanza mínima | Alcance por agente; rechazo estándar | Tabla de ≥5 solicitudes fuera de alcance y la respuesta | `governance.py`, `tests/test_governance.py` |
| Sin alucinaciones | Cifras solo de tools; estado `falta_info` / `escalado` | ≥3 casos con información faltante y la respuesta | `tools/`, `tests/test_missing_info.py` |
| Bitácora | Decorador que registra cada tool | Extracto de ejecuciones reales | `bitacora.py`, `logs/` |
| Interfaz de usuario | Streamlit | Video | `app/streamlit_app.py` |
| Construcción propia | Qué se programó a mano vs. con IA | Sección "Uso de IA" + tabla por módulo | `README.md`, documento |

---

## 5. Medición del impacto (contra la línea base ya medida)

| Métrica | Línea base | Meta | Cómo se mide al final |
|---|---|---|---|
| Tiempo por ejecución (incluye revisión humana) | 30–60 min | ≤ 10 min | Cronometrar ≥3 ejecuciones con el sistema; la app registra el tiempo carga → aprobación |
| Faltantes omitidos | — | 0 | Contrastar el resumen automático con el manual de las mismas bajadas |
| Cifras correctas | — | 100 % iguales a revisión independiente | Recalcular con script independiente / revisión cruzada |
| Retraso en la detección | hasta 7 días | [2] días | Bajada [3]×/semana; tiempo semanal = 3 × (≤10 min) ≤ 30 min < línea base |
| Costo del retraso | 1 UC/día | ↓ UC acumuladas | Σ (días de retraso evitados × UC) en las semanas simuladas |

---

## 6. Riesgos

| Riesgo | Mitigación |
|---|---|
| Tiempo de construcción | Corte de alcance definido; flujo de punta a punta desde F1 |
| Costo / cuota de la API del LLM | Modelo pequeño, temperatura 0; el flujo base no depende del LLM |
| Olist no refleja inventario industrial | Se declara como supuesto; la simulación sigue el esquema de la bajada real |
| Confidencialidad | Ningún dato real de la empresa en el repo; `data/` fuera de git |

---

## 7. Checklist antes de entregar (de la guía)

- [ ] El sistema corre de principio a fin desde la interfaz, con 3 o más agentes.
- [ ] El documento tiene evidencia de los seis requerimientos.
- [ ] El impacto se midió con la misma métrica de la línea base.
- [ ] La presentación incluye el enlace al video; ≤7.5 min, uso desde la interfaz y caso de rechazo o escalamiento.
- [ ] Los datos confidenciales están anonimizados.
- [ ] Todos los integrantes participan en el video y pueden explicar cualquier parte.
