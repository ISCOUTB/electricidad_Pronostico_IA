"""Reajusta los candidatos congelados y controla la única evaluación final."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.dummy import DummyRegressor

from src.evaluation.metrics import (
    persistence_scale,
    regression_metrics,
    relative_mae,
)
from src.models.baselines import _pipeline
from src.models.compare_models import _feature_columns, _make_estimator, _read_partition
from src.models.tune import fit_frozen_estimator


EXPECTED_SEEDS = (42, 43, 44, 45, 46)
EXPECTED_COMBINED_ROWS = 3623
SUCCESS_THRESHOLD = 0.90
FINAL_TAG = "candidatos-congelados"


def _sha256(path: Path) -> str:
    """Calcula el SHA-256 sin alterar el archivo."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _guard_final_run(project_root: Path) -> None:
    """Rechaza una segunda ejecución final antes de abrir cualquier partición."""
    experiments_dir = project_root / "experiments"
    previous_runs = sorted(experiments_dir.glob("final_test_*.json"))
    if previous_runs:
        names = ", ".join(path.name for path in previous_runs)
        raise RuntimeError(
            "La evaluación final ya está registrada; no se vuelve a ejecutar: "
            f"{names}"
        )


def _test_partition_path(project_root: Path) -> Path:
    """Construye la ruta de prueba únicamente para el modo final."""
    return project_root / "data" / "processed" / "test.csv"


def _load_inputs(project_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = yaml.safe_load(
        (project_root / "config" / "config.yaml").read_text(encoding="utf-8")
    )
    frozen_path = project_root / "experiments" / "frozen_candidates.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    for partition in ("train", "val"):
        relative_path = frozen["data"][partition]["file"]
        path = project_root / relative_path
        if _sha256(path) != frozen["data"][partition]["sha256"]:
            raise ValueError(f"El SHA-256 congelado de {partition}.csv no coincide.")
    if tuple(config["model_comparison"]["random_states"]) != EXPECTED_SEEDS:
        raise ValueError("La configuración no contiene exactamente las semillas 42–46.")
    candidates = frozen["candidates"]
    if set(candidates) != {"RF", "HGB"}:
        raise ValueError("El manifiesto debe contener únicamente RF y HGB.")
    for algorithm, candidate in candidates.items():
        if candidate["feature_set"] != "S1" or candidate["target_form"] != "delta":
            raise ValueError(f"El candidato {algorithm} no coincide con el protocolo S1/delta.")
    if candidates["RF"]["criterion"] != "squared_error":
        raise ValueError("RF debe conservar criterion=squared_error.")
    if candidates["HGB"]["loss"] != "absolute_error":
        raise ValueError("HGB debe conservar loss=absolute_error.")
    return config, frozen


def _check_tagged_manifest(project_root: Path) -> dict[str, str]:
    """Comprueba que el manifiesto usado sea el blob de la etiqueta congelada."""
    tag_blob = subprocess.run(
        ["git", "rev-parse", f"{FINAL_TAG}:experiments/frozen_candidates.json"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    local_blob = subprocess.run(
        ["git", "hash-object", "experiments/frozen_candidates.json"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if local_blob != tag_blob:
        raise ValueError("frozen_candidates.json ya no coincide con la etiqueta congelada.")
    return {
        "tag_object": subprocess.run(
            ["git", "rev-parse", FINAL_TAG],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "tag_commit": subprocess.run(
            ["git", "rev-parse", f"{FINAL_TAG}^{{}}"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
    }


def _combine_fit_partitions(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """Une train y validación en orden cronológico tras validar continuidad."""
    train_end = train["target_date"].max()
    val_start = validation["target_date"].min()
    if train_end + pd.Timedelta(days=1) != val_start:
        raise ValueError("train y val no son contiguos o están fuera de orden.")
    if train["target_date"].max() >= validation["target_date"].min():
        raise ValueError("train y val se solapan.")
    combined = pd.concat([train, validation], ignore_index=True)
    combined = combined.sort_values("target_date", kind="stable").reset_index(drop=True)
    if len(combined) != EXPECTED_COMBINED_ROWS:
        raise ValueError(
            f"train+val debe contener {EXPECTED_COMBINED_ROWS} filas; "
            f"se encontraron {len(combined)}."
        )
    dates = combined["target_date"]
    expected_dates = pd.date_range(dates.iloc[0], dates.iloc[-1], freq="D")
    if dates.duplicated().any() or not dates.reset_index(drop=True).equals(
        pd.Series(expected_dates, name="target_date")
    ):
        raise ValueError("train+val tiene fechas duplicadas o discontinuas.")
    return combined


def _metrics(
    evaluated: pd.DataFrame,
    predicted: np.ndarray,
    persistence: np.ndarray,
    mase_scale: float,
) -> dict[str, Any]:
    actual = evaluated["y_next"].to_numpy(dtype=float)
    base = regression_metrics(actual, predicted, mase_scale)
    absolute_errors = np.abs(actual - predicted)
    largest_indices = np.argsort(absolute_errors, kind="stable")[-30:]
    retained = np.ones(len(absolute_errors), dtype=bool)
    retained[largest_indices] = False
    result: dict[str, Any] = {
        **base,
        "rho": relative_mae(actual, predicted, persistence),
        "mae_without_top_30_cop_kwh": (
            float(absolute_errors[retained].mean()) if retained.any() else None
        ),
    }
    years = evaluated["target_date"].dt.year.to_numpy()
    yearly_rho: dict[str, float] = {}
    for year in sorted(np.unique(years)):
        mask = years == year
        yearly_rho[str(year)] = relative_mae(
            actual[mask], predicted[mask], persistence[mask]
        )
        result[f"rho_{year}"] = yearly_rho[str(year)]
    result["rho_by_year"] = yearly_rho
    result["mean_year_rho"] = float(np.mean(list(yearly_rho.values())))
    result["rho_by_hydro_regime"] = _rho_by_group(
        evaluated, actual, predicted, persistence, "hydro_regime"
    )
    result["rho_by_tipo_dia"] = _rho_by_group(
        evaluated, actual, predicted, persistence, "tipo_dia"
    )
    return result


def _rho_by_group(
    frame: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    persistence: np.ndarray,
    column: str,
) -> dict[str, float]:
    groups: dict[str, float] = {}
    for category, indices in frame.groupby(column, sort=True).groups.items():
        positions = np.asarray(list(indices), dtype=int)
        groups[str(category)] = relative_mae(
            actual[positions], predicted[positions], persistence[positions]
        )
    return groups


def _summarize_seed_metrics(
    seed_metrics: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, dict[str, float]]]]:
    scalar_keys = [
        key for key, value in seed_metrics[0].items() if isinstance(value, (int, float))
    ]
    means: dict[str, dict[str, float]] = {}
    for key in scalar_keys:
        values = np.asarray([metrics[key] for metrics in seed_metrics], dtype=float)
        means[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
        }
    subgroup_means: dict[str, dict[str, dict[str, float]]] = {}
    for key in ("rho_by_year", "rho_by_hydro_regime", "rho_by_tipo_dia"):
        categories = seed_metrics[0][key]
        subgroup_means[key] = {}
        for category in categories:
            values = np.asarray(
                [metrics[key][category] for metrics in seed_metrics], dtype=float
            )
            subgroup_means[key][category] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            }
    return means, subgroup_means


def _fit_candidate(
    algorithm: str,
    candidate: dict[str, Any],
    config: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    random_state: int,
) -> Any:
    model_config = {
        "criterion": candidate["criterion"],
        "loss": candidate["loss"],
    }
    estimator = _make_estimator(
        algorithm,
        model_config,
        candidate["target_form"],
        config["baselines"]["B1"]["persistence_column"],
        random_state,
    )
    return fit_frozen_estimator(
        estimator,
        X_train,
        y_train,
        candidate["hyperparameters"],
    )


def _saved_rolling_criterion(
    project_root: Path,
    algorithm: str,
) -> dict[str, Any]:
    comparison_path = project_root / "experiments" / "compare_models_2026-11-26.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    candidate = comparison["candidates"][algorithm]
    if candidate["feature_set"] != "S1":
        raise ValueError(f"El pliegue congelado de {algorithm} no corresponde a S1.")
    folds = candidate["rolling_origin"]["folds"]
    if len(folds) != 5:
        raise ValueError(f"Se esperaban cinco pliegues guardados para {algorithm}.")
    count_better = sum(float(fold["rho"]) < 1.0 for fold in folds)
    fifth_rho = float(folds[4]["rho"])
    return {
        "source": "experiments/compare_models_2026-11-26.json",
        "fold_rho": [float(fold["rho"]) for fold in folds],
        "folds_better_than_persistence": count_better,
        "fold_count": 5,
        "fold_5_rho": fifth_rho,
        "passed": count_better >= 4,
    }


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "pandas": importlib.metadata.version("pandas"),
        "scikit_learn": sklearn.__version__,
        "pyyaml": importlib.metadata.version("PyYAML"),
    }


def _criterion_i(
    model_mae: float,
    persistence_mae: float,
) -> dict[str, Any]:
    ratio = float(model_mae / persistence_mae)
    return {
        "model_mae_cop_kwh": float(model_mae),
        "B1_mae_cop_kwh": float(persistence_mae),
        "ratio_model_to_B1": ratio,
        "threshold": SUCCESS_THRESHOLD,
        "passed": ratio <= SUCCESS_THRESHOLD,
    }


def _render_report(experiment: dict[str, Any]) -> str:
    lines = [
        f"# Evaluación final — {experiment['date']}",
        "",
        "Unidades: COP/kWh. El criterio principal se aplica a HGB-S1; RF-S1 se reporta con la misma regla.",
        "",
        "## Métricas en prueba",
        "",
        "| Modelo | MAE | RMSE | MASE | Mediana AE | ρ | Top-30 del error | MAE sin top-30 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("B0", "B1", "B2", "RF-S1", "HGB-S1"):
        result = experiment["results"][name]
        metrics = (
            result["metrics_mean"] if "metrics_mean" in result else result["metrics"]
        )
        def metric(key: str) -> float:
            value = metrics[key]
            return float(value["mean"] if isinstance(value, dict) else value)
        lines.append(
            f"| {name} | {metric('mae_cop_kwh'):.3f} | "
            f"{metric('rmse_cop_kwh'):.3f} | {metric('mase'):.3f} | "
            f"{metric('median_absolute_error_cop_kwh'):.3f} | "
            f"{metric('rho'):.4f} | "
            f"{metric('top_30_absolute_error_fraction'):.3%} | "
            f"{metric('mae_without_top_30_cop_kwh'):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Criterios del Hito 1",
            "",
            "| Modelo | MAE/modelo ÷ MAE B1 | Criterio (i) | Pliegues mejores que persistencia | ρ pliegue 5 | Criterio (ii) |",
            "|---|---:|---|---:|---:|---|",
        ]
    )
    for name in ("RF-S1", "HGB-S1"):
        criteria = experiment["success_criteria"][name]
        first = criteria["criterion_i"]
        second = criteria["criterion_ii"]
        lines.append(
            f"| {name} | {first['ratio_model_to_B1']:.4f} | "
            f"{first['passed']} | "
            f"{second['folds_better_than_persistence']}/5 | "
            f"{second['fold_5_rho']:.4f} | {second['passed']} |"
        )
    lines.extend(
        [
            "",
            "## ρ por año, régimen hídrico y tipo de día",
            "",
            "| Modelo | ρ por año | ρ por régimen hídrico | ρ por tipo de día |",
            "|---|---|---|---|",
        ]
    )
    for name in ("B0", "B1", "B2", "RF-S1", "HGB-S1"):
        result = experiment["results"][name]
        subgroups = (
            result["subgroups_mean"]
            if "subgroups_mean" in result
            else result["metrics"]
        )
        lines.append(
            f"| {name} | `{json.dumps(subgroups.get('rho_by_year', {}), ensure_ascii=False)}` | "
            f"`{json.dumps(subgroups.get('rho_by_hydro_regime', {}), ensure_ascii=False)}` | "
            f"`{json.dumps(subgroups.get('rho_by_tipo_dia', {}), ensure_ascii=False)}` |"
        )
    lines.extend(
        [
            "",
            "## Procedencia",
            "",
            f"- Datos: `{json.dumps(experiment['data'], ensure_ascii=False)}`",
            f"- Commit: `{experiment['commit_hash']}`",
            f"- Etiqueta: `{json.dumps(experiment['tag_hashes'], ensure_ascii=False)}`",
            f"- Versiones: `{json.dumps(experiment['versions'], ensure_ascii=False)}`",
            "",
        ]
    )
    return "\n".join(lines)


def _write_final_outputs(
    project_root: Path,
    experiment: dict[str, Any],
    prediction_frame: pd.DataFrame,
) -> None:
    experiments_dir = project_root / "experiments"
    prediction_path = (
        experiments_dir / "predictions" / f"final_test_{experiment['date']}.csv"
    )
    report_path = experiments_dir / f"report_final_{experiment['date']}.md"
    result_path = experiments_dir / f"final_test_{experiment['date']}.json"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(prediction_path, index=False)
    report_path.write_text(_render_report(experiment), encoding="utf-8")
    experiment["prediction_file"] = str(prediction_path.relative_to(project_root))
    experiment["report_file"] = str(report_path.relative_to(project_root))
    result_path.write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_final_test(project_root: Path, mode: str) -> dict[str, Any]:
    """Ejecuta dry-run en val o la única evaluación final en test."""
    if mode not in {"dry-run", "final"}:
        raise ValueError("El modo debe ser 'dry-run' o 'final'.")
    tag_hashes: dict[str, str] | None = None
    if mode == "final":
        _guard_final_run(project_root)
        tag_hashes = _check_tagged_manifest(project_root)
    config, frozen = _load_inputs(project_root)
    train_path = project_root / "data" / "processed" / "train.csv"
    validation_path = project_root / "data" / "processed" / "val.csv"
    train = _read_partition(train_path)
    validation = _read_partition(validation_path)

    if mode == "dry-run":
        fit_frame = train
        evaluated = validation
    else:
        fit_frame = _combine_fit_partitions(train, validation)
        test_path = _test_partition_path(project_root)
        evaluated = _read_partition(test_path)

    fit_y = fit_frame["y_next"].to_numpy(dtype=float)
    train_y = train["y_next"].to_numpy(dtype=float)
    mase_scale = persistence_scale(train_y)
    persistence_column = config["baselines"]["B1"]["persistence_column"]
    persistence = evaluated[persistence_column].to_numpy(dtype=float)
    results: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}

    b0 = DummyRegressor(strategy=config["baselines"]["B0"]["strategy"])
    b0.fit(np.zeros((len(fit_y), 1)), fit_y)
    results["B0"] = {
        "metrics": _metrics(
            evaluated,
            b0.predict(np.zeros((len(evaluated), 1))),
            persistence,
            mase_scale,
        ),
        "parameters": {
            "estimator": "DummyRegressor",
            "strategy": config["baselines"]["B0"]["strategy"],
        },
    }
    predictions["B0"] = b0.predict(np.zeros((len(evaluated), 1)))

    results["B1"] = {
        "metrics": _metrics(evaluated, persistence, persistence, mase_scale),
        "parameters": {
            "estimator": "persistencia",
            "persistence_column": persistence_column,
        },
    }
    predictions["B1"] = persistence.copy()

    price_columns = config["feature_groups"]["price"]
    ridge = fit_frozen_estimator(
        _pipeline(alpha=10.0),
        fit_frame[price_columns],
        fit_y,
        {},
    )
    predictions["B2"] = ridge.predict(evaluated[price_columns])
    results["B2"] = {
        "metrics": _metrics(evaluated, predictions["B2"], persistence, mase_scale),
        "parameters": {
            "estimator": "StandardScaler + Ridge",
            "features": price_columns,
            "alpha": 10.0,
        },
    }

    feature_columns = _feature_columns(config, "S1")
    for algorithm in ("RF", "HGB"):
        candidate = frozen["candidates"][algorithm]
        seed_results: list[dict[str, Any]] = []
        seed_predictions: list[np.ndarray] = []
        for random_state in EXPECTED_SEEDS:
            model = _fit_candidate(
                algorithm,
                candidate,
                config,
                fit_frame[feature_columns],
                fit_y,
                random_state,
            )
            predicted = model.predict(evaluated[feature_columns])
            seed_predictions.append(predicted)
            seed_results.append(
                {
                    "seed": random_state,
                    "metrics": _metrics(
                        evaluated, predicted, persistence, mase_scale
                    ),
                }
            )
        mean_metrics, subgroup_means = _summarize_seed_metrics(
            [run["metrics"] for run in seed_results]
        )
        name = f"{algorithm}-S1"
        results[name] = {
            "metrics_mean": mean_metrics,
            "subgroups_mean": subgroup_means,
            "seed_metrics": seed_results,
            "parameters": {
                "feature_set": "S1",
                "feature_columns": feature_columns,
                "target_form": candidate["target_form"],
                "hyperparameters": candidate["hyperparameters"],
                "seeds": list(EXPECTED_SEEDS),
            },
        }
        predictions[name] = np.mean(np.stack(seed_predictions), axis=0)

    success_criteria: dict[str, Any] = {}
    b1_mae = results["B1"]["metrics"]["mae_cop_kwh"]
    for algorithm in ("RF", "HGB"):
        name = f"{algorithm}-S1"
        model_mae = results[name]["metrics_mean"]["mae_cop_kwh"]["mean"]
        success_criteria[name] = {
            "criterion_i": _criterion_i(model_mae, b1_mae),
            "criterion_ii": _saved_rolling_criterion(project_root, algorithm),
        }
    experiment_date = date.today().isoformat()
    experiment: dict[str, Any] = {
        "date": experiment_date,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "primary_model": "HGB-S1",
        "mase_scale_train_cop_kwh": mase_scale,
        "data": {
            "train": {
                "file": "data/processed/train.csv",
                "sha256": _sha256(train_path),
                "rows": len(train),
            },
            "val": {
                "file": "data/processed/val.csv",
                "sha256": _sha256(validation_path),
                "rows": len(validation),
            },
            "evaluation": {
                "file": (
                    "data/processed/val.csv"
                    if mode == "dry-run"
                    else "data/processed/test.csv"
                ),
                "sha256": (
                    _sha256(validation_path)
                    if mode == "dry-run"
                    else _sha256(test_path)
                ),
                "rows": len(evaluated),
            },
            "fit_rows": len(fit_frame),
            "fit_period": "train" if mode == "dry-run" else "train+val cronológico",
        },
        "commit_hash": (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if mode == "final"
            else None
        ),
        "tag_hashes": tag_hashes,
        "versions": _versions(),
        "results": results,
        "success_criteria": success_criteria,
        "prediction_aggregation": (
            "Para RF-S1 y HGB-S1, cada fila contiene la media de las predicciones "
            "de las cinco semillas; métricas y criterios usan la media de las "
            "métricas por semilla."
        ),
    }

    prediction_frame = pd.DataFrame(
        {
            "fecha": experiment_date,
            "target_date": evaluated["target_date"].dt.strftime("%Y-%m-%d"),
            "y_real": evaluated["y_next"].to_numpy(dtype=float),
            "persistencia": persistence,
            "pred_B0": predictions["B0"],
            "pred_B1": predictions["B1"],
            "pred_B2": predictions["B2"],
            "pred_RF-S1": predictions["RF-S1"],
            "pred_HGB-S1": predictions["HGB-S1"],
            "hydro_regime": evaluated["hydro_regime"].to_numpy(),
            "tipo_dia": evaluated["tipo_dia"].to_numpy(),
            "año": evaluated["target_date"].dt.year.to_numpy(),
        }
    )
    if mode == "final":
        experiment["success_criteria"]["threshold_source"] = (
            "Hito 1: MAE modelo / MAE B1 <= 0.90; 4 de 5 pliegues"
        )
        _write_final_outputs(project_root, experiment, prediction_frame)
    else:
        experiment["validation_reference_comparison"] = _compare_with_validation(
            project_root, results
        )
    return experiment


def _compare_with_validation(
    project_root: Path,
    results: dict[str, Any],
) -> dict[str, Any] | None:
    """Compara semilla 42 con las métricas guardadas de la fase de selección."""
    reference_path = (
        project_root / "experiments" / "compare_models_2026-11-26.json"
    )
    if not reference_path.exists():
        return None
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    comparison: dict[str, Any] = {}
    keys = (
        "mae_cop_kwh",
        "median_absolute_error_cop_kwh",
        "rho",
        "rho_2023",
        "rho_2024",
        "mean_year_rho",
        "top_30_absolute_error_fraction",
        "mae_without_top_30_cop_kwh",
    )
    all_match = True
    for algorithm in ("RF", "HGB"):
        source = next(
            result
            for result in reference["results"]
            if result["algorithm"] == algorithm and result["feature_set"] == "S1"
        )
        seed42 = next(
            run for run in source["seed_results"] if run["random_state"] == 42
        )
        actual = results[f"{algorithm}-S1"]["seed_metrics"][0]["metrics"]
        differences = {
            key: float(actual[key] - seed42["validation_metrics"][key])
            for key in keys
        }
        matches = all(abs(value) <= 1e-9 for value in differences.values())
        comparison[algorithm] = {
            "seed": 42,
            "matches_within_1e-9": matches,
            "differences": differences,
        }
        all_match = all_match and matches
    return {
        "reference_file": "experiments/compare_models_2026-11-26.json",
        "tolerance": 1e-9,
        "all_match": all_match,
        "models": comparison,
    }


def _print_summary(experiment: dict[str, Any]) -> None:
    print(f"Modo: {experiment['mode']}; conjunto evaluado: {experiment['data']['evaluation']['file']}")
    print("| Modelo | MAE | RMSE | MASE | Mediana AE | rho |")
    print("|---|---:|---:|---:|---:|---:|")
    for name in ("B0", "B1", "B2", "RF-S1", "HGB-S1"):
        result = experiment["results"][name]
        metrics = (
            result["metrics_mean"] if "metrics_mean" in result else result["metrics"]
        )
        print(
            f"| {name} | {metrics['mae_cop_kwh']['mean'] if isinstance(metrics['mae_cop_kwh'], dict) else metrics['mae_cop_kwh']:.3f} | "
            f"{metrics['rmse_cop_kwh']['mean'] if isinstance(metrics['rmse_cop_kwh'], dict) else metrics['rmse_cop_kwh']:.3f} | "
            f"{metrics['mase']['mean'] if isinstance(metrics['mase'], dict) else metrics['mase']:.3f} | "
            f"{metrics['median_absolute_error_cop_kwh']['mean'] if isinstance(metrics['median_absolute_error_cop_kwh'], dict) else metrics['median_absolute_error_cop_kwh']:.3f} | "
            f"{metrics['rho']['mean'] if isinstance(metrics['rho'], dict) else metrics['rho']:.4f} |"
        )
    if experiment.get("validation_reference_comparison") is not None:
        comparison = experiment["validation_reference_comparison"]
        print(f"Coincide con compare_models (semilla 42, tolerancia 1e-9): {comparison['all_match']}")
        for algorithm, values in comparison["models"].items():
            print(f"  {algorithm}: diferencias {values['differences']}")
    if experiment["mode"] == "final":
        print(
            "Archivos guardados: "
            f"experiments/final_test_{experiment['date']}.json, "
            f"experiments/predictions/final_test_{experiment['date']}.csv, "
            f"experiments/report_final_{experiment['date']}.md"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="ajusta con train y valida en val")
    modes.add_argument("--final", action="store_true", help="evalúa una sola vez en test")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    mode = "final" if arguments.final else "dry-run"
    _print_summary(run_final_test(root, mode))


if __name__ == "__main__":
    main()
