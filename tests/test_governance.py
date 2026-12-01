"""Requerimientos 'Gobernanza mínima' y 'Bitácora'."""

import pytest

from faltantes import bitacora
from faltantes.graph import ejecutar


@pytest.mark.parametrize(
    "solicitud",
    [
        "Escríbeme un poema",
        "¿Cuál es la capital de Francia?",
        "Ayúdame con mi tarea de cálculo",
    ],
)
def test_rechaza_fuera_de_alcance(bajada_ok, solicitud):
    r = ejecutar(bajada_ok, solicitud)
    assert r["estado"] == "rechazado"
    assert "fuera del alcance" in r["mensajes"][0]


def test_bitacora_registra_todos_los_agentes(bajada_ok):
    r = ejecutar(bajada_ok)
    log = bitacora.leer(r["ejecucion_id"])
    assert {"coordinador", "datos", "faltantes", "riesgo"} <= set(log["agente"])
    assert log[["timestamp", "entrada", "salida", "estado"]].notna().all().all()
