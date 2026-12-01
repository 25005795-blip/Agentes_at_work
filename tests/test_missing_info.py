"""Requerimiento 'Sin alucinaciones': si falta información, el sistema lo dice o lo pide."""

from faltantes.graph import ejecutar
from faltantes.tools.validacion import validar_bajada


def test_columna_faltante(bajada_ok):
    r = validar_bajada(bajada_ok.drop(columns=["punto_reorden"]))
    assert r["estado"] == "falta_info"
    assert any("punto_reorden" in p for p in r["problemas"])


def test_duplicados_y_fecha_invalida(bajada_ok):
    malo = bajada_ok.copy()
    malo.loc[1, "material"] = "M1"
    malo.loc[2, "fecha_bajada"] = "no-es-fecha"
    problemas = " ".join(validar_bajada(malo)["problemas"])
    assert "duplicados" in problemas and "fechas inválidas" in problemas


def test_sistema_se_detiene_y_pide_correccion(bajada_ok):
    r = ejecutar(bajada_ok.drop(columns=["stock_actual"]))
    assert r["estado"] == "falta_info"
    assert r.get("resumen") is None


def test_sin_modelo_no_inventa_riesgo(bajada_ok, monkeypatch, tmp_path):
    from faltantes.tools import riesgo

    monkeypatch.setattr(riesgo, "MODELO_RIESGO_PATH", tmp_path / "no_existe.joblib")
    r = ejecutar(bajada_ok)
    assert r["riesgo"]["estado"] == "falta_info"
    assert r["resumen"]["dias_retraso_esperado"].isna().all()
