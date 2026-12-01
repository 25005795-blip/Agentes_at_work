"""F5: ejecución paso a paso para la UI, registro de impacto y arranque de la app."""

from pathlib import Path

from faltantes import impacto
from faltantes.graph import NOMBRES_PASOS, ejecutar_por_pasos

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_por_pasos_recorre_los_cuatro_agentes(bajada_ok):
    pasos = list(ejecutar_por_pasos(bajada_ok))
    nodos = [n for n, _, _ in pasos]
    assert nodos == list(NOMBRES_PASOS)
    estado_final = pasos[-1][2]
    assert estado_final["resumen"] is not None and estado_final["informe"]


def test_por_pasos_se_detiene_si_falta_info(bajada_ok):
    pasos = list(ejecutar_por_pasos(bajada_ok.drop(columns=["stock_actual"])))
    assert [n for n, _, _ in pasos] == ["coordinador_entrada", "datos"]
    assert pasos[-1][1]["estado"] == "falta_info"


def test_registro_de_impacto(tmp_path):
    ruta = tmp_path / "ejecuciones.csv"
    impacto.registrar_revision("e1", "b.xlsx", "2026-11-23", 27, 12.3, 240, "aprobado", ruta=ruta)
    impacto.registrar_revision("e2", "b.xlsx", "2026-11-23", 27, 10.0, 300, "rechazado", ruta=ruta)
    df = impacto.leer_ejecuciones(ruta)
    assert df["minutos_total"].tolist() == [4.0, 5.0]
    assert df["decision"].tolist() == ["aprobado", "rechazado"]


def test_app_flujo_completo_hasta_aprobar(bajada_ok, monkeypatch, tmp_path):
    import time

    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(impacto, "EJECUCIONES_CSV", tmp_path / "ejecuciones.csv")
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["bajada"] = bajada_ok
    at.session_state["t0"] = time.time() - 120  # el archivo se cargó hace 2 minutos
    at.run()

    next(b for b in at.button if b.label == "Ejecutar agentes").click().run()
    assert not at.exception
    assert any(m.label == "Faltantes" and m.value == "2" for m in at.metric)

    next(b for b in at.button if b.label.startswith("✅ Aprobar")).click().run()
    assert not at.exception
    assert any("Aprobado" in s.value for s in at.success)
    registro = impacto.leer_ejecuciones()
    assert registro["decision"].tolist() == ["aprobado"]
    assert 1.9 < registro["minutos_total"].iloc[0] < 3


def test_app_arranca_sin_errores():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.startswith("📦")
    boton = next(b for b in at.button if b.label == "Ejecutar agentes")
    assert boton.disabled  # sin archivo cargado no se puede ejecutar
