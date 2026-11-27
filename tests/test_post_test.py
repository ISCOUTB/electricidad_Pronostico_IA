"""Pruebas de reportes posteriores y límites de lectura."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.post_test import run_post_test
from src.evaluation.post_test_v2 import run_post_test_v2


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
        json.dumps(
            {
                "data": {"evaluation": {"sha256": "saved-test-hash"}},
                "prediction_file": (
                    "experiments\\predictions\\final_test_2026-11-26.csv"
                ),
            }
        ),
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
    test = pd.DataFrame(
        {
            "target_date": targets,
            "y_next": actual,
            "price_t": persistence,
            "aportes_t": 20.0,
            "aportes_media_hist_t": 10.0,
            "aportes_ratio_t": 2.0,
            "volumen_util_t": 500.0,
        }
    )
    test.to_csv(processed / "test.csv", index=False)
    train = pd.DataFrame(
        {
            "target_date": pd.date_range("2020-01-01", periods=20, freq="D"),
            "y_next": np.full(20, 100.0),
            "price_t": np.full(20, 98.0),
        }
    )
    train.to_csv(processed / "train.csv", index=False)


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


def test_post_test_v2_corrects_case_dates_and_checks_test_values(tmp_path):
    _write_post_test_inputs(tmp_path)
    original_cases = tmp_path / "experiments" / "error_cases_2026-11-26.csv"
    original_cases.write_text("original stays untouched\n", encoding="utf-8")

    cases_path, evidence_path = run_post_test_v2(tmp_path)
    cases = pd.read_csv(cases_path)
    test = pd.read_csv(tmp_path / "data" / "processed" / "test.csv")
    matched = cases.merge(test, on="target_date", validate="one_to_one")

    assert len(cases) == 15
    assert (
        pd.to_datetime(cases["fecha_t"]) + pd.Timedelta(days=1)
        == pd.to_datetime(cases["target_date"])
    ).all()
    assert np.array_equal(matched["y_real"], matched["y_next"])
    assert "Secuencia de precios desde t−6 hasta t+1" in evidence_path.read_text(
        encoding="utf-8"
    )
    assert original_cases.read_text(encoding="utf-8") == "original stays untouched\n"
