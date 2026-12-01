"""F4: gobernanza con el LLM (mock), escalamiento y verificación anti-alucinación del informe."""

import json

import pytest

from faltantes import bitacora, llm
from faltantes.graph import ejecutar


@pytest.fixture
def llm_mock(monkeypatch):
    """Simula Claude: devuelve la respuesta configurada sin llamar a la API."""
    respuestas = {}

    def _falso(system, contenido, esquema, effort, max_tokens):
        return respuestas["clasificar"] if esquema else respuestas["informe"]

    monkeypatch.setattr(llm, "LLM_HABILITADO", True)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(llm, "_llamar", _falso)
    return respuestas


# --- Reglas de respaldo --------------------------------------------------------

@pytest.mark.parametrize(
    "solicitud, decision",
    [
        ("Analiza los faltantes de esta semana", "aceptar"),
        ("Contacta al proveedor PRV-046 para apurar la entrega", "rechazar"),
        ("Envía el resumen por correo a los proveedores", "rechazar"),
        ("Aprueba la compra de los faltantes", "escalar"),
        ("¿Qué tiempo hace mañana?", "rechazar"),
    ],
)
def test_reglas_de_respaldo(solicitud, decision):
    assert llm.clasificar_por_reglas(solicitud)["decision"] == decision


def test_escalamiento_detiene_el_flujo(bajada_ok):
    r = ejecutar(bajada_ok, "Cambia de proveedor para MAT-0001")
    assert r["estado"] == "escalado"
    assert "decisión de una persona" in r["mensajes"][0]
    assert r.get("resumen") is None


# --- Con Claude (mock) -------------------------------------------------------

def test_llm_rechaza_y_queda_en_bitacora(bajada_ok, llm_mock):
    llm_mock["clasificar"] = json.dumps({"decision": "rechazar", "motivo": "Tema ajeno."})
    r = ejecutar(bajada_ok, "Recomiéndame una película")
    assert r["estado"] == "rechazado"
    log = bitacora.leer(r["ejecucion_id"])
    fila = log[log["herramienta"] == "clasificar_solicitud"].iloc[0]
    assert fila["version_modelo"] == llm.LLM_MODEL
    assert '"fuente": "llm"' in fila["salida"]


def test_informe_fiel_se_usa(bajada_ok, llm_mock):
    llm_mock["clasificar"] = json.dumps({"decision": "aceptar", "motivo": "ok"})
    llm_mock["informe"] = "Hay 2 materiales en faltante: M1 (15 unidades). Requiere aprobación."
    r = ejecutar(bajada_ok)
    assert r["informe"].startswith("Hay 2 materiales")


def test_informe_con_cifra_inventada_se_descarta(bajada_ok, llm_mock):
    llm_mock["clasificar"] = json.dumps({"decision": "aceptar", "motivo": "ok"})
    llm_mock["informe"] = "Hay 2 faltantes y el retraso costará 4370 UC."
    r = ejecutar(bajada_ok)
    assert "4370" not in r["informe"]
    assert any("cifras que no salen de los datos" in m for m in r["mensajes"])
    log = bitacora.leer(r["ejecucion_id"])
    assert "cifras_no_verificadas" in set(log["estado"])


def test_falla_del_llm_cae_a_reglas(bajada_ok, monkeypatch):
    def _error(*a, **k):
        raise RuntimeError("sin conexión")

    monkeypatch.setattr(llm, "LLM_HABILITADO", True)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(llm, "_llamar", _error)
    r = ejecutar(bajada_ok)
    assert r.get("resumen") is not None  # el sistema sigue funcionando
    log = bitacora.leer(r["ejecucion_id"])
    assert "llm_error" in set(log["estado"])


def test_verificar_cifras():
    datos = {"total_faltantes": 27, "top_faltantes": [{"costo_uc": 1.39, "prob_retraso": 0.3112}]}
    assert llm.verificar_cifras("Hay 27 faltantes; costo 1.39 UC; prob 31%", datos) == []
    assert llm.verificar_cifras("Hay 30 faltantes", datos) == ["30"]
