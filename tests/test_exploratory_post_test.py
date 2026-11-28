"""Pruebas del análisis exploratorio post hoc sin reentrenar modelos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.exploratory_post_test import (
    add_transition_and_changes,
    calculate_tau,
)


ROOT = Path(__file__).resolve().parents[1]


def test_tau_is_median_of_train_changes_only():
    train = pd.DataFrame(
        {
            "y_next": [110.0, 108.0, 130.0, 125.0],
            "price_t": [100.0, 100.0, 100.0, 100.0],
        }
    )
    assert calculate_tau(train) == 17.5


def test_transition_t1_matches_test_tipo_dia():
    test_dates = pd.DataFrame(
        {
            "target_date": pd.date_range("2026-07-01", periods=5, freq="D"),
            "y_next": [100.0, 101.0, 102.0, 103.0, 104.0],
            "price_t": [99.0, 100.0, 101.0, 102.0, 103.0],
            "target_is_non_working": [False, False, False, True, True],
        }
    )
    predictions = pd.DataFrame(
        {
            "target_date": test_dates["target_date"],
            "y_real": test_dates["y_next"],
            "persistencia": test_dates["price_t"],
            "pred_HGB-S1": test_dates["price_t"] + 1.0,
            "pred_RF-S1": test_dates["price_t"] - 1.0,
            "tipo_dia": np.where(
                test_dates["target_is_non_working"],
                "no_laboral",
                "habil",
            ),
        }
    )
    frame = add_transition_and_changes(predictions, test_dates, tau=5.0)
    assert len(frame) == 5
    assert (frame["direccion_B1"] == "estable").all()
    for _, row in frame.iterrows():
        assert row["t1_status"] == (
            "no lab"
            if row["target_is_non_working"]
            else "lab"
        )
