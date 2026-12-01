"""Bitácora de ejecuciones: hora, agente, entrada, herramienta, salida, versión de modelo y estado.

Cada registro se guarda en SQLite (para consultar) y en JSONL (para extraer evidencia).
"""

from __future__ import annotations

from datetime import datetime
import functools
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable
import uuid

from faltantes.config import BITACORA_DB, BITACORA_JSONL, MODELO_RIESGO_VERSION

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bitacora (
    id TEXT PRIMARY KEY,
    ejecucion_id TEXT,
    timestamp TEXT,
    agente TEXT,
    herramienta TEXT,
    entrada TEXT,
    salida TEXT,
    version_modelo TEXT,
    estado TEXT,
    duracion_ms REAL
)
"""


def nueva_ejecucion() -> str:
    """Id que agrupa todos los pasos de una misma corrida del sistema."""
    return uuid.uuid4().hex[:12]


def _resumir(obj: Any, max_len: int = 2000) -> str:
    """Serializa entradas/salidas a texto acotado (los DataFrames se resumen por forma)."""
    try:
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            return json.dumps({"dataframe": list(obj.shape), "columnas": list(obj.columns)})
    except ImportError:
        pass
    texto = json.dumps(obj, default=str, ensure_ascii=False)
    return texto if len(texto) <= max_len else texto[:max_len] + "…"


def registrar(
    ejecucion_id: str,
    agente: str,
    herramienta: str | None,
    entrada: Any,
    salida: Any,
    estado: str,
    duracion_ms: float | None = None,
    version_modelo: str | None = None,
    db_path: Path | None = None,
    jsonl_path: Path | None = None,
) -> dict:
    """Escribe un registro en la bitácora y lo devuelve."""
    db_path = db_path or BITACORA_DB
    jsonl_path = jsonl_path or BITACORA_JSONL
    fila = {
        "id": uuid.uuid4().hex,
        "ejecucion_id": ejecucion_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "agente": agente,
        "herramienta": herramienta,
        "entrada": _resumir(entrada),
        "salida": _resumir(salida),
        "version_modelo": version_modelo,
        "estado": estado,
        "duracion_ms": duracion_ms,
    }
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.execute(_SCHEMA)
        con.execute(
            f"INSERT INTO bitacora ({', '.join(fila)}) VALUES ({', '.join('?' * len(fila))})",
            list(fila.values()),
        )
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(fila, ensure_ascii=False) + "\n")
    return fila


def con_bitacora(agente: str, usa_modelo: bool = False) -> Callable:
    """Decorador para tools: registra entrada, salida, duración y estado automáticamente.

    La tool decorada debe recibir `ejecucion_id` como argumento con nombre.
    """

    def decorador(func: Callable) -> Callable:
        @functools.wraps(func)
        def envoltura(*args, ejecucion_id: str, **kwargs):
            inicio = datetime.now()
            entrada = {"args": args, "kwargs": kwargs}
            version = MODELO_RIESGO_VERSION if usa_modelo else None
            try:
                salida = func(*args, **kwargs)
                estado = salida.get("estado", "ok") if isinstance(salida, dict) else "ok"
                return salida
            except Exception as e:
                salida, estado = {"error": str(e)}, "error"
                raise
            finally:
                ms = (datetime.now() - inicio).total_seconds() * 1000
                registrar(ejecucion_id, agente, func.__name__, entrada, salida, estado, ms, version)

        return envoltura

    return decorador


def leer(ejecucion_id: str | None = None, db_path: Path | None = None):
    """Devuelve la bitácora como DataFrame (opcionalmente filtrada por ejecución)."""
    import pandas as pd

    db_path = db_path or BITACORA_DB

    if not db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(db_path) as con:
        if ejecucion_id:
            return pd.read_sql(
                "SELECT * FROM bitacora WHERE ejecucion_id = ? ORDER BY timestamp",
                con,
                params=[ejecucion_id],
            )
        return pd.read_sql("SELECT * FROM bitacora ORDER BY timestamp", con)
