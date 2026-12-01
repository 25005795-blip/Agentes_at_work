# multiagente-faltantes

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Sistema multiagente (LangGraph + Streamlit) que recibe la bajada semanal de inventario, detecta los
faltantes de stock, estima el riesgo de retraso de cada proveedor y prepara un resumen priorizado
para Compras, que una persona revisa y aprueba antes de enviarlo.

Data Science at Work · Sección A · Dueño de la tarea: Mario Ochoa.
Mapa de ruta: [docs/MAPA_DE_RUTA.md](docs/MAPA_DE_RUTA.md)

## Inicio rápido

```bash
pip install -r requirements.txt        # instala dependencias y el paquete `faltantes` (-e .)
cp .env.example .env                   # completar OPENROUTER_API_KEY
python faltantes/dataset.py descargar  # Olist → data/raw/
python faltantes/dataset.py simular    # bajadas de demostración → data/processed/
python faltantes/dataset.py prueba     # 4 semanas reales no vistas → data/processed/prueba/
make train                             # modelo de riesgo → models/riesgo_v2.joblib
make app                               # streamlit run app/streamlit_app.py
make test
```

## Datos de prueba

El maestro de materiales y el modelo de riesgo usan solo pedidos de Olist **anteriores al 30-jul-2018**
(`FECHA_CORTE`). Las 4 semanas siguientes (30-jul a 26-ago-2018) quedan como prueba:
`data/processed/prueba/bajada_prueba_01..04.xlsx` usan el consumo real de cada semana y el retraso real
de un envío del proveedor; `verdad_oc.csv` guarda ese retraso real para evaluar al Agente de Riesgo.

## Evaluación (F6)

```bash
python faltantes/evaluacion.py            # o: make evaluar
python faltantes/evaluacion.py --sin-llm  # sin llamadas al LLM
```

Genera `reports/evaluacion/RESUMEN.md` y sus CSV:
- **Faltantes del sistema vs. recálculo independiente.** El recálculo lee el Excel celda por celda con openpyxl.
- **Agente de Riesgo vs. retraso real.** Usa `verdad_oc.csv`.
- **Batería de gobernanza.** Incluye rechazos y escalamientos.
- **Bajadas con errores**, que deben dar `falta_info`.
- **Extracto de la bitácora** y tiempos de procesamiento.

## Agentes

Para ver cómo se construyó cada agente, sus prompts y las correcciones aplicadas, abre [notebooks/1.0-mo-construccion-agentes.ipynb](notebooks/1.0-mo-construccion-agentes.ipynb).

| Agente | Hace | No hace | Código |
|---|---|---|---|
| Coordinador | Recibe la solicitud, revisa el alcance, delega, integra el informe y pide aprobación | Contactar proveedores, calcular cifras | `faltantes/agents/coordinador.py` |
| Datos | Valida columnas, tipos, fechas, duplicados y nulos | Analizar faltantes | `faltantes/agents/datos.py` |
| Faltantes | Detecta y prioriza los faltantes (UC × días de retraso) y arma el resumen | Contactar proveedores | `faltantes/agents/faltantes_agent.py` |
| Riesgo de retraso | Calcula P(retraso), los días esperados y los factores SHAP | Decidir compras | `faltantes/agents/riesgo.py` |

Las cifras salen solo de funciones en `faltantes/tools/`. Claude vía OpenRouter (`faltantes/llm.py`) clasifica
el alcance de cada solicitud y redacta el informe; cada número del informe se verifica contra los datos.
Sin `OPENROUTER_API_KEY` el sistema funciona con reglas de respaldo y plantilla.

## Organización del proyecto

```
├── Makefile               <- make data / train / app / test / lint
├── README.md
├── .env.example           <- variables de entorno (copiar a .env; .env no va a git)
├── app
│   └── streamlit_app.py   <- interfaz: carga, alertas, aprobación, bitácora
├── data
│   ├── external           <- datos de terceros
│   ├── interim            <- datos intermedios
│   ├── processed          <- bajadas semanales simuladas
│   └── raw                <- Olist original (inmutable)
├── docs
│   └── MAPA_DE_RUTA.md    <- plan del proyecto
├── logs                   <- bitacora.sqlite / bitacora.jsonl
├── models                 <- modelos versionados (riesgo_vX.joblib)
├── notebooks              <- exploración (nombrar: 1.0-iniciales-descripcion.ipynb)
├── references             <- guías del curso, diccionario de datos
├── reports
│   └── figures            <- gráficas para el documento final
├── requirements.txt
├── pyproject.toml
├── tests                  <- gobernanza, información faltante, validación
└── faltantes              <- paquete principal
    ├── config.py          <- rutas, esquema de la bajada, parámetros (.env)
    ├── dataset.py         <- descarga Olist + simulación de la bajada semanal
    ├── features.py        <- features para el modelo de riesgo
    ├── modeling
    │   ├── train.py       <- entrena y versiona el modelo de riesgo
    │   └── predict.py
    ├── plots.py
    ├── state.py           <- estado compartido del grafo
    ├── graph.py           <- orquestación LangGraph
    ├── governance.py      <- alcance de cada agente y mensaje de rechazo
    ├── bitacora.py        <- registro de cada ejecución y herramienta
    ├── llm.py             <- Claude: clasificación de alcance y redacción verificada
    ├── agents             <- coordinador, datos, faltantes, riesgo
    └── tools              <- validacion, faltantes, riesgo (funciones verificables)
```
