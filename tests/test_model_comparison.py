"""Pruebas de transformación de objetivo y selección de candidatos."""

import numpy as np
import pandas as pd

from src.models.compare_models import _choose_candidate
from src.models.targets import TargetFormRandomForestRegressor


def test_random_forest_wrapper_predicts_in_original_price_scale():
    features = pd.DataFrame(
        {
            "price_t": [100, 110, 120, 130, 140, 150],
            "signal": [0, 1, 2, 3, 4, 5],
        },
        dtype=float,
    )
    target = np.array([101, 111, 121, 131, 141, 151], dtype=float)
    model = TargetFormRandomForestRegressor(
        target_form="delta",
        n_estimators=5,
        random_state=42,
    ).fit(features, target)

    prediction = model.predict(features)

    assert prediction.shape == target.shape
    assert np.isfinite(prediction).all()
    assert np.allclose(prediction - features["price_t"], 1.0)


def test_candidate_tie_prefers_feature_set_with_fewer_columns():
    candidates = [
        {
            "algorithm": "HGB",
            "feature_set": "S2",
            "feature_columns": list(range(55)),
            "summary": {"mean_year_rho": {"mean": 0.98}},
            "seed42_hyperparameters": {"max_iter": 100},
        },
        {
            "algorithm": "HGB",
            "feature_set": "S1",
            "feature_columns": list(range(23)),
            "summary": {"mean_year_rho": {"mean": 0.99}},
            "seed42_hyperparameters": {"max_iter": 200},
        },
        {
            "algorithm": "HGB",
            "feature_set": "S0",
            "feature_columns": list(range(16)),
            "summary": {"mean_year_rho": {"mean": 1.01}},
            "seed42_hyperparameters": {"max_iter": 300},
        },
    ]

    winner = _choose_candidate(candidates, tie_threshold=0.02)

    assert winner["feature_set"] == "S1"
    assert winner["seed42_hyperparameters"] == {"max_iter": 200}
