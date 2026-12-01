"""F3: features sin fuga de información y estimación de riesgo sin inventar datos."""

import pandas as pd
import pytest

from faltantes.features import M_SUAVIZADO, construir_entrenamiento
from faltantes.tools import riesgo


@pytest.fixture
def raw_mini(tmp_path):
    pd.DataFrame(
        {
            "product_id": ["A"],
            "product_category_name": ["x"],
            "product_weight_g": [100],
            "product_length_cm": [10],
            "product_height_cm": [10],
            "product_width_cm": [10],
        }
    ).to_csv(tmp_path / "olist_products_dataset.csv", index=False)
    pd.DataFrame({"seller_id": ["S1"], "seller_state": ["SP"]}).to_csv(
        tmp_path / "olist_sellers_dataset.csv", index=False
    )
    return tmp_path


def _items():
    compra = pd.to_datetime(["2018-01-01", "2018-01-02", "2018-01-03"])
    limite = compra + pd.Timedelta(days=2)
    entrega = [limite[0] + pd.Timedelta(days=3), limite[1] - pd.Timedelta(days=1), limite[2]]
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "order_item_id": [1, 1, 1],
            "product_id": ["A"] * 3,
            "seller_id": ["S1"] * 3,
            "price": [10.0] * 3,
            "freight_value": [1.0] * 3,
            "shipping_limit_date": limite,
            "order_purchase_timestamp": compra,
            "order_delivered_carrier_date": pd.to_datetime(entrega),
        }
    )


def test_etiqueta_y_historial_sin_fuga(raw_mini):
    d = construir_entrenamiento(_items(), raw_dir=raw_mini)
    assert d["retraso"].tolist() == [1, 0, 0]
    assert d["dias_retraso"].iloc[0] == pytest.approx(3)
    # El primer pedido no ve su propia etiqueta; el segundo ve solo el primero
    assert d["n_previos_vendedor"].tolist() == [0, 1, 2]
    tasa_global = 1 / 3
    assert d["tasa_retraso_vendedor"].iloc[0] == pytest.approx(tasa_global)
    esperado = (1 + M_SUAVIZADO * tasa_global) / (1 + M_SUAVIZADO)
    assert d["tasa_retraso_vendedor"].iloc[1] == pytest.approx(esperado)


requiere_modelo = pytest.mark.skipif(
    not (riesgo.modelo_disponible() and riesgo.MAESTRO_PATH.exists()),
    reason="Requiere `make train` y `dataset.py simular`",
)


@requiere_modelo
def test_material_desconocido_queda_sin_estimacion():
    maestro = pd.read_csv(riesgo.MAESTRO_PATH)
    faltantes = pd.DataFrame(
        {
            "material": [maestro["material"].iloc[0], "MAT-9999"],
            "proveedor": [maestro["proveedor"].iloc[0], "PRV-999"],
            "fecha_bajada": ["2026-11-30"] * 2,
        }
    )
    r = riesgo.estimar_riesgo(faltantes)
    assert r["estado"] == "ok"
    assert r["sin_historial"] == ["MAT-9999"]
    assert pd.isna(r["dias_retraso_esperado"].iloc[1])
    assert 0 <= r["prob_retraso"].iloc[0] <= 1


@requiere_modelo
def test_bitacora_registra_version_del_modelo(bajada_ok):
    from faltantes import bitacora
    from faltantes.graph import ejecutar

    r = ejecutar(bajada_ok)
    log = bitacora.leer(r["ejecucion_id"])
    assert log.loc[log["agente"] == "riesgo", "version_modelo"].notna().all()
