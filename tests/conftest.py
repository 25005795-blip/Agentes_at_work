import pandas as pd
import pytest

from faltantes import bitacora, llm


@pytest.fixture(autouse=True)
def bitacora_temporal(tmp_path, monkeypatch):
    """Cada test escribe su propia bitácora, sin tocar logs/."""
    monkeypatch.setattr(bitacora, "BITACORA_DB", tmp_path / "bitacora.sqlite")
    monkeypatch.setattr(bitacora, "BITACORA_JSONL", tmp_path / "bitacora.jsonl")


@pytest.fixture(autouse=True)
def sin_llm(monkeypatch):
    """Por defecto los tests no llaman a la API (reglas de respaldo). Ver test_llm.py para mocks."""
    monkeypatch.setattr(llm, "LLM_HABILITADO", False)


@pytest.fixture
def bajada_ok():
    return pd.DataFrame(
        {
            "material": ["M1", "M2", "M3"],
            "descripcion": ["rodamiento", "filtro", "correa"],
            "proveedor": ["P1", "P2", "P1"],
            "stock_actual": [5, 100, 0],
            "demanda_semanal": [10, 10, 4],
            "punto_reorden": [20, 30, 8],
            "cantidad_en_oc": [0, 0, 2],
            "fecha_compromiso_oc": ["2026-12-03", "2026-12-04", "2026-12-05"],
            "fecha_bajada": ["2026-11-30"] * 3,
        }
    )
