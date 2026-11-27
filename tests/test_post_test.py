"""Pruebas del análisis posterior sin abrir test.csv."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.post_test import run_post_test


def _write_post_test_inputs(root: Path) -> None:
    experiments = root / "experiments"
    predictions_dir = experiments / "predictions"
    processed = root / "data" / "processed"
    interim = root / "data" / "interim"
    for path in (predictions_dir, processed, interim):
        path.mkdir(parents=True)

    targets = pd.date_range("2025-01-08", periods=80, freq="D")
    actual = np.full(len(targets), 100.0)
    persistence = np.full(len(targets), 90.0)
    hgb = np.full(len(targets), 98.0)
    hgb[:5] = 120.0
    rf = np.full(len(targets), 99.0)
    predictions = pd.DataFrame(
        {
            "fecha": "2026-11-26",
            "target_date": targets.strftime("%Y-%m-%d"),
            "y_real": actual,
            "persistencia": persistence,
            "pred_HGB-S1": hgb,
            "pred_RF-S1": rf,
            "hydro_regime": np.where(np.arange(len(targets)) % 2, "alto", "bajo"),
            "tipo_dia": np.where(np.arange(len(targets)) % 2, "habil", "no_laboral"),
            "año": targets.year,
        }
    )
    predictions.to_csv(
        predictions_dir / "final_test_2026-11-26.csv", index=False
    )
    (experiments / "final_test_2026-11-26.json").write_text(
        json.dumps({"data": {"evaluation": {"sha256": "saved-test-hash"}}}),
        encoding="utf-8",
    )

    val = pd.DataFrame(
        {
            "hydro_regime": ["alto", "bajo", "medio", "alto"],
            "tipo_dia": ["habil", "habil", "no_laboral", "no_laboral"],
            "year": [2023, 2023, 2024, 2024],
        }
    )
    val.to_csv(processed / "val.csv", index=False)
    source_dates = pd.date_range("2024-12-20", targets[-1] - pd.Timedelta(days=1), freq="D")
    daily_wide = pd.DataFrame(
        {
            "date": source_dates.strftime("%Y-%m-%d"),
            "PPPrecBolsNaci": np.arange(len(source_dates), dtype=float) + 100,
            "AporEner": np.full(len(source_dates), 20.0),
            "AporEnerMediHist": np.full(len(source_dates), 10.0),
            "VoluUtilDiarEner": np.arange(len(source_dates), dtype=float) + 500,
            "not_used": np.full(len(source_dates), "must not be read"),
        }
    )
    daily_wide.to_csv(interim / "daily_wide.csv", index=False)


def test_post_test_uses_saved_predictions_and_never_opens_test_csv(
    tmp_path, monkeypatch
):
    _write_post_test_inputs(tmp_path)
    original_read_csv = pd.read_csv

    def guarded_read_csv(path, *args, **kwargs):
        if Path(path).name == "test.csv":
            pytest.fail("post_test no debe abrir test.csv")
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    result = run_post_test(tmp_path)

    assert result["bootstrap"]["models"]["14"]["HGB"]["replicates"] == 2000
    assert set(result["group_counts"]) == {"val", "test"}
    cases = pd.read_csv(tmp_path / result["case_file"])
    assert {
        "fecha_t",
        "target_date",
        "y_real",
        "persistencia",
        "error_HGB-S1",
        "error_RF-S1",
        "hydro_regime",
        "tipo_dia",
        "año",
        "PPPrecBolsNaci(t)",
        "cambio_precio_7d",
        "aportes_ratio_t",
        "volumen_util_t",
    }.issubset(cases.columns)
    assert len(cases) == result["case_selection"]["unique_days"]
    assert (
        pd.to_datetime(cases["fecha_t"])
        == pd.to_datetime(cases["target_date"]) - pd.Timedelta(days=1)
    ).all()
    assert result["context_variables"]["aportes_ratio_t"].startswith("AporEner /")
