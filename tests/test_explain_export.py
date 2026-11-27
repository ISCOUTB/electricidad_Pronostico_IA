"""Pruebas de límites de lectura para explicación y exportación."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import src.evaluation.explain as explain_module
from src.evaluation.explain import run_explain
from src.models.export_model import _read_test_variables


def _write_explain_project(root: Path) -> None:
    config_dir = root / "config"
    processed = root / "data" / "processed"
    experiments = root / "experiments"
    for path in (config_dir, processed, experiments):
        path.mkdir(parents=True)

    def frame(dates: pd.DatetimeIndex, offset: int) -> pd.DataFrame:
        values = np.arange(offset, offset + len(dates), dtype=float)
        return pd.DataFrame(
            {
                "target_date": dates,
                "y_next": 100 + values % 7,
                "price_t": 98 + values % 5,
                "price_lag_1": 97 + values % 6,
                "price_lag_2": 96 + values % 7,
                "price_lag_3": 95 + values % 8,
                "demand_t": 200 + values,
                "target_day_of_week": dates.dayofweek,
                "aportes_ratio_t": 0.5 + values % 4,
                "hydro_regime": np.where(values % 2, "alto", "bajo"),
                "tipo_dia": np.where(values % 2, "habil", "no_laboral"),
                "year": dates.year,
            }
        )

    train_path = processed / "train.csv"
    val_path = processed / "val.csv"
    frame(pd.date_range("2020-01-01", periods=35), 0).to_csv(
        train_path, index=False
    )
    frame(pd.date_range("2023-01-01", periods=16), 35).to_csv(
        val_path, index=False
    )
    config = {
        "baselines": {"B1": {"persistence_column": "price_t"}},
        "model_comparison": {"random_states": [42, 43, 44, 45, 46]},
        "feature_groups": {
            "price": ["price_t", "price_lag_1", "price_lag_2", "price_lag_3"],
            "demand": ["demand_t"],
            "calendar": ["target_day_of_week"],
            "hydro": ["aportes_ratio_t"],
        },
        "ablation_sets": {
            "S1": ["price", "demand", "calendar", "hydro"],
        },
    }
    (config_dir / "config.yaml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )
    frozen = {
        "data": {
            "train": {
                "file": "data/processed/train.csv",
                "sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            },
            "val": {
                "file": "data/processed/val.csv",
                "sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
            },
        },
        "candidates": {
            "RF": {
                "feature_set": "S1",
                "target_form": "delta",
                "criterion": "squared_error",
                "loss": None,
                "hyperparameters": {
                    "n_estimators": 3,
                    "min_samples_leaf": 2,
                    "max_features": 1.0,
                    "max_depth": 2,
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
                    "max_iter": 4,
                    "learning_rate": 0.1,
                    "l2_regularization": 0.0,
                },
            },
        },
    }
    (experiments / "frozen_candidates.json").write_text(
        json.dumps(frozen), encoding="utf-8"
    )


def test_explain_uses_only_train_and_validation(tmp_path, monkeypatch):
    _write_explain_project(tmp_path)
    original_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        if Path(path).name == "test.csv":
            pytest.fail("explain no debe abrir test.csv")
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    result = run_explain(tmp_path)

    assert result["fit_dataset"] == "train only"
    assert result["dataset"] == "validation only"
    assert set(result["feature_groups"]) == {"price", "demand", "calendar", "hydro"}
    assert all(
        group["mae_increase_cop_kwh"]["repetitions"]
        and len(group["mae_increase_cop_kwh"]["repetitions"]) == 10
        for group in result["feature_groups"].values()
    )


def test_price_permutation_keeps_persistence_anchor_fixed(tmp_path, monkeypatch):
    _write_explain_project(tmp_path)
    seen_anchors = []

    class RecordingModel:
        def predict(self, features):
            seen_anchors.append(features["price_t"].to_numpy(copy=True))
            return (
                features["price_t"].to_numpy(dtype=float)
                + features["aportes_ratio_t"].to_numpy(dtype=float)
            )

    monkeypatch.setattr(
        explain_module, "_fit_candidate", lambda *args, **kwargs: RecordingModel()
    )
    result = run_explain(tmp_path)
    expected = pd.read_csv(tmp_path / "data" / "processed" / "val.csv")[
        "price_t"
    ].to_numpy()

    assert seen_anchors
    assert all(np.array_equal(anchor, expected) for anchor in seen_anchors)
    assert result["anchor"]["permuted"] is False
    assert len(result["feature_importance"]["hydro"]) == 1
    assert len(result["feature_importance"]["price_top_3_without_anchor"]) == 3


def test_export_reads_only_declared_feature_columns(tmp_path, monkeypatch):
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "price_t": [10.0, 20.0],
            "hydro": [0.2, 0.4],
            "y_next": [11.0, 18.0],
        }
    ).to_csv(test_csv, index=False)
    original_read_csv = pd.read_csv
    observed_usecols = []

    def restricted_read_csv(path, *args, **kwargs):
        observed_usecols.append(kwargs.get("usecols"))
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", restricted_read_csv)
    features = _read_test_variables(test_csv, ["price_t", "hydro"])

    assert features.columns.tolist() == ["price_t", "hydro"]
    assert observed_usecols == [["price_t", "hydro"]]
    assert "y_next" not in features.columns
