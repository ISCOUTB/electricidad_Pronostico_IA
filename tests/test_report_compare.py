"""Pruebas del reporte construido con resultados guardados."""

from src.evaluation.report_compare import build_report


def _report_inputs():
    results = []
    scores = {
        "RF": {"S0": 1.03, "S1": 1.01, "S2": 1.00},
        "HGB": {"S0": 0.98, "S1": 0.995, "S2": 1.02},
    }
    counts = {
        "RF": {"S0": 2, "S1": 3, "S2": 1},
        "HGB": {"S0": 5, "S1": 4, "S2": 2},
    }
    for algorithm in ("RF", "HGB"):
        for feature_set in ("S0", "S1", "S2"):
            mean_year_rho = scores[algorithm][feature_set]
            results.append(
                {
                    "algorithm": algorithm,
                    "feature_set": feature_set,
                    "feature_count": {"S0": 16, "S1": 23, "S2": 53}[
                        feature_set
                    ],
                    "summary": {
                        "mae_cop_kwh": {"mean": 65.0, "std": 1.0},
                        "median_absolute_error_cop_kwh": {
                            "mean": 35.0,
                            "std": 0.5,
                        },
                        "rho": {"mean": 0.99, "std": 0.01},
                        "rho_2023": {"mean": 0.98, "std": 0.02},
                        "rho_2024": {"mean": 1.00, "std": 0.01},
                        "mean_year_rho": {
                            "mean": mean_year_rho,
                            "std": 0.02,
                        },
                        "top_30_absolute_error_fraction": {
                            "mean": 0.31,
                            "std": 0.01,
                        },
                        "mae_without_top_30_cop_kwh": {
                            "mean": 45.0,
                            "std": 0.8,
                        },
                    },
                    "seed_results": [
                        {
                            "validation_metrics": {
                                "rho": 0.9 if index < counts[algorithm][feature_set] else 1.1
                            }
                        }
                        for index in range(5)
                    ],
                    "rolling_origin": {
                        "folds_with_rho_below_1": 3,
                        "folds": [
                            {
                                "fold": 1,
                                "training_start": "2015-01-01",
                                "training_end": "2019-01-01",
                                "evaluation_start": "2019-01-02",
                                "evaluation_end": "2020-01-01",
                                "validation_fraction": 0.0,
                                "period_group": "mostly_training",
                                "rho": 0.95,
                            },
                            {
                                "fold": 5,
                                "training_start": "2015-01-01",
                                "training_end": "2023-01-01",
                                "evaluation_start": "2023-01-02",
                                "evaluation_end": "2024-01-01",
                                "validation_fraction": 1.0,
                                "period_group": "mostly_validation",
                                "rho": 0.97,
                            },
                        ],
                        "rho_by_period_group": {
                            "mostly_training": {"fold_count": 1, "mean_rho": 0.95},
                            "mostly_validation": {
                                "fold_count": 1,
                                "mean_rho": 0.97,
                            },
                        },
                    },
                }
            )

    comparison = {
        "results": results,
        "candidates": {
            algorithm: {
                "feature_set": "S1" if algorithm == "RF" else "S0",
                "validation_rho_by_subgroup": {
                    "hydro_regime": {"bajo": 0.9, "alto": 1.0},
                    "tipo_dia": {"habil": 0.95, "no_laboral": 1.05},
                },
            }
            for algorithm in ("RF", "HGB")
        },
    }
    frozen = {
        "candidates": {
            "RF": {"feature_set": "S1"},
            "HGB": {"feature_set": "S0"},
        }
    }
    return comparison, frozen


def test_report_applies_tolerance_and_reports_s0_proximity():
    comparison, frozen = _report_inputs()

    report = build_report(comparison, frozen)

    assert "gana S1" in report
    assert "S0 dentro de 0,02 del mejor: No." in report
    assert "gana S0" in report
    assert "S0 dentro de 0,02 del mejor: Si." in report
    assert "coincide con la aplicacion" in report


def test_report_counts_saved_seed_runs_and_separates_rolling_groups():
    comparison, frozen = _report_inputs()

    report = build_report(comparison, frozen)

    assert "| RF | S0 | 2 | 5 |" in report
    assert "| HGB | S2 | 2 | 5 |" in report
    assert "Ventanas mayoritariamente dentro de train" in report
    assert "Ventanas mayoritariamente en val" in report
    assert "Regimen hidrico" in report
    assert "Tipo de dia" in report
    assert "Ninguno de los solicitados." in report


def test_report_names_missing_saved_metrics_instead_of_estimating_them():
    comparison, frozen = _report_inputs()
    del comparison["results"][0]["summary"]["mae_cop_kwh"]

    report = build_report(comparison, frozen)

    assert "Datos no guardados" in report
    assert "RF/S0: summary.mae_cop_kwh.mean/std" in report
