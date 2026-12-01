from faltantes.tools.faltantes import detectar_faltantes
from faltantes.tools.validacion import validar_bajada


def test_bajada_valida(bajada_ok):
    assert validar_bajada(bajada_ok)["estado"] == "ok"


def test_detecta_faltantes(bajada_ok):
    f = detectar_faltantes(bajada_ok)
    assert set(f["material"]) == {"M1", "M3"}
    assert f.set_index("material").loc["M1", "cantidad_faltante"] == 15
