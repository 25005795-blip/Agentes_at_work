"""F1: la bajada simulada respeta el esquema y los errores sembrados se detectan."""

import pandas as pd
import pytest

from faltantes.config import COLUMNAS_BAJADA
from faltantes.dataset import sembrar_errores, simular_bajadas
from faltantes.tools.validacion import validar_bajada


@pytest.fixture
def maestro():
    return pd.DataFrame(
        {
            "material": [f"MAT-{i:04d}" for i in range(1, 21)],
            "descripcion": ["item"] * 20,
            "proveedor": [f"PRV-{i % 5:03d}" for i in range(20)],
            "demanda_semanal": [10] * 20,
            "lead_time_dias": [3] * 20,
            "punto_reorden": [10] * 20,
        }
    )


def test_bajadas_tienen_esquema_y_son_validas(maestro):
    bajadas = simular_bajadas(maestro, semanas=3, inicio="2026-11-02", semilla=1)
    assert len(bajadas) == 3
    for b in bajadas:
        assert list(b.columns) == COLUMNAS_BAJADA
        assert validar_bajada(b)["estado"] == "ok"
        assert (b["stock_actual"] >= 0).all()


def test_simulacion_reproducible(maestro):
    a = simular_bajadas(maestro, 2, "2026-11-02", semilla=7)
    b = simular_bajadas(maestro, 2, "2026-11-02", semilla=7)
    pd.testing.assert_frame_equal(a[-1], b[-1])


def test_errores_sembrados_se_detectan(maestro):
    bajada = simular_bajadas(maestro, 1, "2026-11-02", semilla=1)[0]
    for nombre, caso in sembrar_errores(bajada, semilla=1).items():
        assert validar_bajada(caso)["estado"] == "falta_info", nombre


def test_oc_sin_fecha_es_problema(bajada_ok):
    malo = bajada_ok.copy()
    malo.loc[0, "cantidad_en_oc"] = 5
    malo.loc[0, "fecha_compromiso_oc"] = None
    assert any("sin fecha de compromiso" in p for p in validar_bajada(malo)["problemas"])


def test_sin_oc_puede_no_tener_fecha(bajada_ok):
    ok = bajada_ok.copy()
    ok.loc[0, "fecha_compromiso_oc"] = None  # cantidad_en_oc = 0
    assert validar_bajada(ok)["estado"] == "ok"


def test_modo_prueba_usa_consumo_y_retraso_reales(maestro):
    import numpy as np

    n = len(maestro)
    consumo = np.full((2, n), 3.0)
    retraso = np.full((2, n), np.nan)
    retraso[0, :5] = [0, 0, 2.5, 0, 4]  # 5 proveedores con dato real en la semana 1
    verdad = []
    bajadas = simular_bajadas(maestro, 2, "2018-07-30", 1, consumo_real=consumo,
                              retraso_real=retraso, verdad=verdad)
    # El consumo real (3 unidades) se descuenta del stock entre semanas
    sin_oc = bajadas[0]["cantidad_en_oc"].eq(0) & bajadas[1]["cantidad_en_oc"].eq(0)
    dif = bajadas[0]["stock_actual"] - bajadas[1]["stock_actual"]
    assert (dif[sin_oc & (bajadas[0]["stock_actual"] >= 3)] == 3).all()
    # Cada OC abierta queda en la verdad con su fuente y retraso real
    v = pd.DataFrame(verdad)
    assert set(v["fuente"]) <= {"olist_real", "sin_datos"}
    assert v.loc[v["fuente"] == "sin_datos", "retraso_real"].isna().all()
    # La bajada muestra el compromiso, no la llegada real
    assert all(validar_bajada(b)["estado"] == "ok" for b in bajadas)
