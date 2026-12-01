from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# Load environment variables from .env file if it exists
load_dotenv()

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]
logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# If tqdm is installed, configure loguru with tqdm.write
# https://github.com/Delgan/loguru/issues/135
try:
    from tqdm import tqdm

    logger.remove(0)
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except ModuleNotFoundError:
    pass

# --- Configuración del sistema multiagente ---
import os  # noqa: E402

LOGS_DIR = PROJ_ROOT / "logs"
BITACORA_DB = LOGS_DIR / "bitacora.sqlite"
BITACORA_JSONL = LOGS_DIR / "bitacora.jsonl"

# LLM vía OpenRouter. Requiere OPENROUTER_API_KEY en .env; sin ella se usan reglas de respaldo.
LLM_MODEL = os.getenv("LLM_MODEL", "anthropic/claude-haiku-5.5")
LLM_HABILITADO = os.getenv("LLM_HABILITADO", "1") == "1"
UC_POR_DIA = float(os.getenv("UC_POR_DIA", "1"))
MODELO_RIESGO_VERSION = os.getenv("MODELO_RIESGO_VERSION", "v2")

# Corte temporal: el maestro y el modelo usan solo pedidos ANTERIORES a esta fecha.
# Las 4 semanas siguientes (30-jul a 26-ago-2018) son datos de prueba no vistos.
FECHA_CORTE = os.getenv("FECHA_CORTE", "2018-07-30")
MODELO_RIESGO_PATH = MODELS_DIR / f"riesgo_{MODELO_RIESGO_VERSION}.joblib"

# Esquema esperado de la bajada semanal (sustituto del Excel de SAP)
COLUMNAS_BAJADA = [
    "material",
    "descripcion",
    "proveedor",
    "stock_actual",
    "demanda_semanal",
    "punto_reorden",
    "cantidad_en_oc",
    "fecha_compromiso_oc",
    "fecha_bajada",
]
