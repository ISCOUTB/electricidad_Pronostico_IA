"""Pruebas de transformación e inversión de objetivos."""

import numpy as np
import pandas as pd
import pytest

from src.models.targets import inverse_target, transform_target


@pytest.mark.parametrize("target_form", ["level", "delta"])
def test_inverse_target_recovers_next_price(target_form):
    features = pd.DataFrame({"persistence_price": [100.0, 120.0, 90.0]})
    y_next = np.array([103.0, 117.5, 95.0])
    transformed = transform_target(
        y_next,
        features,
        target_form=target_form,
        persistence_column="persistence_price",
    )
    recovered = inverse_target(
        transformed,
        features,
        target_form=target_form,
        persistence_column="persistence_price",
    )
    np.testing.assert_array_equal(recovered, y_next)


def test_zero_delta_prediction_reproduces_persistence_exactly():
    features = pd.DataFrame({"configured_persistence": [100.25, 80.0, 99.99]})
    prediction = inverse_target(
        np.zeros(len(features)),
        features,
        target_form="delta",
        persistence_column="configured_persistence",
    )
    np.testing.assert_array_equal(
        prediction,
        features["configured_persistence"].to_numpy(),
    )
