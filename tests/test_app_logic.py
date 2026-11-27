"""Pruebas de inferencia aislada y rangos del prototipo."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.app_logic import AppLogic, load_feature_frame


ROOT = Path(__file__).resolve().parents[1]


def test_app_logic_reproduces_saved_test_predictions_from_features_only():
    """Reproduce HGB-S1 sin solicitar fechas, objetivo ni columnas auxiliares."""
    logic = AppLogic.load(ROOT)
    test_features = load_feature_frame(
        ROOT / "data" / "processed" / "test.csv",
        logic.feature_columns,
    )
    actual_predictions = logic.predict_frame(test_features)
    saved = pd.read_csv(
        ROOT / "experiments" / "predictions" / "final_test_2026-11-26.csv",
        usecols=["pred_HGB-S1"],
    )["pred_HGB-S1"].to_numpy(dtype=float)

    assert len(actual_predictions) == 678
    np.testing.assert_allclose(actual_predictions, saved, rtol=0.0, atol=1e-9)


def test_out_of_range_detects_value_beyond_train_and_validation_bounds():
    """Detecta de forma explícita una entrada fuera del rango conocido."""
    logic = AppLogic.load(ROOT)
    row = pd.Series(logic.train_min, dtype=float)
    feature = logic.feature_columns[0]
    row[feature] = logic.train_max[feature] + 1.0

    outside = logic.out_of_range(row)

    assert feature in outside
    assert outside[feature]["value"] > outside[feature]["max"]


def test_prediction_rejects_nan_infinite_and_text_values():
    """Las entradas inválidas producen un error legible en vez de una predicción."""
    logic = AppLogic.load(ROOT)
    row = logic.train_min.astype(float).to_dict()
    for invalid in (np.nan, np.inf, "texto"):
        invalid_row = dict(row)
        invalid_row[logic.feature_columns[0]] = invalid
        try:
            logic.predict_next(invalid_row)
        except ValueError as error:
            assert "numérica y finita" in str(error)
        else:
            raise AssertionError("Se aceptó una entrada inválida.")
