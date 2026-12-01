"""Registro de ejecuciones revisadas por una persona, para medir el impacto contra la línea base.

Cada vez que alguien aprueba o rechaza un resumen en la app se guarda una fila en
reports/ejecuciones_sistema.csv con el tiempo total (carga del archivo → decisión humana),
que es la misma métrica de la línea base (30–60 min por ejecución, incluyendo revisión).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from faltantes.config import REPORTS_DIR

EJECUCIONES_CSV = REPORTS_DIR / "ejecuciones_sistema.csv"

LINEA_BASE_MIN = (30, 60)  # minutos por ejecución semanal (propuesta)
META_MIN = 10


def registrar_revision(
    ejecucion_id: str,
    archivo: str,
    fecha_bajada: str | None,
    n_faltantes: int,
    segundos_sistema: float,
    segundos_total: float,
    decision: str,
    comentario: str = "",
    ruta: Path | None = None,
) -> dict:
    ruta = ruta or EJECUCIONES_CSV
    fila = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ejecucion_id": ejecucion_id,
        "archivo": archivo,
        "fecha_bajada": fecha_bajada,
        "n_faltantes": n_faltantes,
        "segundos_sistema": round(segundos_sistema, 1),
        "minutos_total": round(segundos_total / 60, 2),
        "decision": decision,
        "comentario": comentario,
    }
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([fila]).to_csv(ruta, mode="a", header=not ruta.exists(), index=False)
    return fila


def leer_ejecuciones(ruta: Path | None = None) -> pd.DataFrame:
    ruta = ruta or EJECUCIONES_CSV
    return pd.read_csv(ruta) if ruta.exists() else pd.DataFrame()
