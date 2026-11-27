"""Pruebas aisladas del protocolo de evaluación final."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.models.final_test import (
    EXPECTED_COMBINED_ROWS,
    _combine_fit_partitions,
    run_final_test,
)
from src.models.targets import TargetFormRandomForestRegressor


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_dry_run_project(root: Path) -> None:
    (root / "config").mkdir(parents=True)
    (root / "data" / "processed").mkdir(parents=True)
    experiments = root / "experiments"
    experiments.mkdir()
    train_dates = pd.date_range("2022-10-13", periods=80, freq="D")
    val_dates = pd.date_range(train_dates[-1] + pd.Timedelta(days=1), periods=731, freq="D")

    def frame(dates: pd.DatetimeIndex, offset: int) -> pd.DataFrame:
        positions = np.arange(offset, offset + len(dates), dtype=float)
        price = 40 + positions % 11
        return pd.DataFrame(
            {
                "target_date": dates,
                "y_next": price + (positions % 5) - 2,
                "price_t": price,
                "signal": positions / 10,
                "hydro": positions % 7,
                "hydro_regime": np.where(positions % 2, "alto", "bajo"),
                "tipo_dia": np.where(positions % 2, "habil", "no_laboral"),
                "year": dates.year,
            }
        )

    train_path = root / "data" / "processed" / "train.csv"
    val_path = root / "data" / "processed" / "val.csv"
    frame(train_dates, 0).to_csv(train_path, index=False)
    frame(val_dates, 80).to_csv(val_path, index=False)
    config = {
        "baselines": {
            "B0": {"strategy": "mean"},
            "B1": {"persistence_column": "price_t"},
        },
        "model_comparison": {"random_states": [42, 43, 44, 45, 46]},
        "feature_groups": {
            "price": ["price_t", "signal"],
            "hydro": ["hydro"],
        },
        "ablation_sets": {"S1": ["price", "hydro"]},
    }
    (root / "config" / "config.yaml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )
    frozen = {
        "data": {
            "train": {
                "file": "data/processed/train.csv",
                "sha256": _sha256(train_path),
            },
            "val": {
                "file": "data/processed/val.csv",
                "sha256": _sha256(val_path),
            },
        },
        "candidates": {
            "RF": {
                "feature_set": "S1",
                "target_form": "delta",
                "criterion": "squared_error",
                "loss": None,
                "hyperparameters": {
                    "n_estimators": 5,
                    "min_samples_leaf": 2,
                    "max_features": 1.0,
                    "max_depth": 3,
                },
            },
            "HGB": {
                "feature_set": "S1",
                "target_form": "delta",
                "criterion": None,
                "loss": "absolute_error",
                "hyperparameters": {
                    "min_samples_leaf": 2,
                    "max_leaf_nodes": 3,
                    "max_iter": 5,
                    "learning_rate": 0.1,
                    "l2_regularization": 0.0,
                },
            },
        },
    }
    (experiments / "frozen_candidates.json").write_text(
        json.dumps(frozen), encoding="utf-8"
    )
    compare = {
        "results": [
            {
                "algorithm": algorithm,
                "feature_set": "S1",
                "seed_results": [
                    {
                        "random_state": 42,
                        "validation_metrics": {
                            key: 0.0
                            for key in (
                                "mae_cop_kwh",
                                "median_absolute_error_cop_kwh",
                                "rho",
                                "rho_2023",
                                "rho_2024",
                                "mean_year_rho",
                                "top_30_absolute_error_fraction",
                                "mae_without_top_30_cop_kwh",
                            )
                        },
                    }
                ],
            }
            for algorithm in ("RF", "HGB")
        ],
        "candidates": {
            algorithm: {
                "feature_set": "S1",
                "rolling_origin": {
                    "folds": [{"rho": 0.9 if fold < 5 else 1.1} for fold in range(5)]
                },
            }
            for algorithm in ("RF", "HGB")
        }
    }
    (experiments / "compare_models_2026-11-26.json").write_text(
        json.dumps(compare), encoding="utf-8"
    )


def test_dry_run_does_not_construct_or_open_test_path(tmp_path, monkeypatch):
    _write_dry_run_project(tmp_path)

    def forbidden_test_path(_root):
        pytest.fail("dry-run intentó construir la ruta de test.csv")

    monkeypatch.setattr(
        "src.models.final_test._test_partition_path", forbidden_test_path
    )
    original_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        if Path(path).name == "test.csv":
            pytest.fail("dry-run intentó abrir test.csv")
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    result = run_final_test(tmp_path, "dry-run")

    assert result["mode"] == "dry-run"
    assert result["data"]["fit_rows"] == 80
    assert result["data"]["evaluation"]["file"] == "data/processed/val.csv"
    assert not list((tmp_path / "experiments").glob("final_test_*.json"))


def test_final_guard_rejects_second_run_before_reading_partitions(
    tmp_path, monkeypatch
):
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    (experiments / "final_test_2026-11-26.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        pd,
        "read_csv",
        lambda *_args, **_kwargs: pytest.fail("el guard debe preceder a la lectura"),
    )

    with pytest.raises(RuntimeError, match="ya está registrada"):
        run_final_test(tmp_path, "final")


def test_final_fit_frame_is_exact_contiguous_train_plus_validation():
    train_dates = pd.date_range("2015-01-31", periods=2892, freq="D")
    val_dates = pd.date_range(train_dates[-1] + pd.Timedelta(days=1), periods=731, freq="D")
    train = pd.DataFrame(
        {"target_date": train_dates, "marker": np.arange(len(train_dates))}
    )
    validation = pd.DataFrame(
        {
            "target_date": val_dates,
            "marker": np.arange(len(train_dates), len(train_dates) + len(val_dates)),
        }
    )

    combined = _combine_fit_partitions(train, validation)

    assert len(combined) == EXPECTED_COMBINED_ROWS == 3623
    assert combined["target_date"].is_monotonic_increasing
    np.testing.assert_array_equal(combined["marker"], np.arange(3623))


def test_delta_candidate_prediction_is_reconstructed_in_price_scale():
    features = pd.DataFrame(
        {"price_t": [100.0, 110.0, 120.0, 130.0], "signal": [0.0, 1.0, 2.0, 3.0]}
    )
    target = np.array([103.0, 108.0, 121.0, 129.0])
    model = TargetFormRandomForestRegressor(
        target_form="delta",
        persistence_column="price_t",
        n_estimators=5,
        max_depth=2,
        random_state=42,
    ).fit(features, target)

    prediction = model.predict(features)

    np.testing.assert_allclose(
        prediction,
        features["price_t"].to_numpy() + model.model_.predict(features),
    )
