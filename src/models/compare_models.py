"""Compara Random Forest e HistGradientBoosting con ablación de variables."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import date, datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from src.evaluation.metrics import relative_mae, regression_metrics
from src.models.targets import (
    TargetFormRandomForestRegressor,
    TargetFormRegressor,
)
from src.models.tune import tune_estimator


MODEL_NAMES = ("RF", "HGB")
FEATURE_SETS = ("S0", "S1", "S2")
METRIC_KEYS = (
    "mae_cop_kwh",
    "median_absolute_error_cop_kwh",
    "rho",
    "rho_2023",
    "rho_2024",
    "mean_year_rho",
    "top_30_absolute_error_fraction",
    "mae_without_top_30_cop_kwh",
)


def _read_partition(path: Path) -> pd.DataFrame:
    """Carga y valida únicamente la partición solicitada por nombre."""
    frame = pd.read_csv(path)
    required = {
        "target_date",
        "y_next",
        "price_t",
        "hydro_regime",
        "tipo_dia",
        "year",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: faltan columnas {sorted(missing)}.")
    frame["target_date"] = pd.to_datetime(frame["target_date"], errors="raise")
    frame = frame.sort_values("target_date", kind="stable").reset_index(drop=True)
    if frame["target_date"].duplicated().any():
        raise ValueError(f"{path.name}: target_date duplicadas.")
    if not np.isfinite(frame["y_next"].to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name}: y_next contiene valores no finitos.")
    return frame


def _sha256(path: Path) -> str:
    """Calcula el SHA-256 de una partición."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _commit_hash(project_root: Path) -> str:
    """Devuelve el commit base registrado para el experimento."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _feature_columns(config: dict[str, Any], feature_set: str) -> list[str]:
    """Expande un grupo de ablación y conserva el orden configurado."""
    groups = config["ablation_sets"][feature_set]
    return [
        column
        for group_name in groups
        for column in config["feature_groups"][group_name]
    ]


def _make_estimator(
    algorithm: str,
    model_config: dict[str, Any],
    target_form: str,
    persistence_column: str,
    random_state: int,
) -> Any:
    """Construye el estimador con la semilla y pérdida declaradas."""
    if algorithm == "RF":
        return TargetFormRandomForestRegressor(
            target_form=target_form,
            persistence_column=persistence_column,
            criterion=model_config["criterion"],
            random_state=random_state,
        )
    if algorithm == "HGB":
        return TargetFormRegressor(
            target_form=target_form,
            persistence_column=persistence_column,
            loss=model_config["loss"],
            random_state=random_state,
        )
    raise ValueError(f"Algoritmo desconocido: {algorithm!r}.")


def _validation_metrics(
    validation: pd.DataFrame,
    predictions: np.ndarray,
    persistence_column: str,
    mase_scale: float,
) -> dict[str, float]:
    """Calcula errores globales, anuales y sensibilidad top-30."""
    actual = validation["y_next"].to_numpy(dtype=float)
    persistence = validation[persistence_column].to_numpy(dtype=float)
    absolute_errors = np.abs(actual - predictions)
    base = regression_metrics(actual, predictions, mase_scale)
    result = {
        "mae_cop_kwh": base["mae_cop_kwh"],
        "median_absolute_error_cop_kwh": base[
            "median_absolute_error_cop_kwh"
        ],
        "rho": relative_mae(actual, predictions, persistence),
        "top_30_absolute_error_fraction": base[
            "top_30_absolute_error_fraction"
        ],
    }

    yearly_rho: dict[str, float] = {}
    dates = validation["target_date"].dt.year.to_numpy()
    for year in (2023, 2024):
        mask = dates == year
        if not mask.any():
            raise ValueError(f"val.csv no contiene observaciones del año {year}.")
        yearly_rho[str(year)] = relative_mae(
            actual[mask], predictions[mask], persistence[mask]
        )
    result["rho_2023"] = yearly_rho["2023"]
    result["rho_2024"] = yearly_rho["2024"]
    result["mean_year_rho"] = float(np.mean(list(yearly_rho.values())))

    largest = np.argsort(absolute_errors, kind="stable")[-30:]
    retained = np.ones(len(validation), dtype=bool)
    retained[largest] = False
    result["mae_without_top_30_cop_kwh"] = float(
        absolute_errors[retained].mean()
    )
    return result


def _summarize_seed_metrics(
    seed_results: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Resume las métricas por semilla como media y desviación muestral."""
    summary: dict[str, dict[str, float]] = {}
    for key in METRIC_KEYS:
        values = np.asarray(
            [result["validation_metrics"][key] for result in seed_results],
            dtype=float,
        )
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }
    return summary


def _rolling_origin(
    combined: pd.DataFrame,
    feature_columns: list[str],
    persistence_column: str,
    target_form: str,
    algorithm: str,
    model_config: dict[str, Any],
    best_params: dict[str, Any],
    cv_splits: int,
    random_state: int,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
) -> dict[str, Any]:
    """Evalúa parámetros fijos en folds temporales de train seguido de val."""
    X = combined[feature_columns]
    y = combined["y_next"].to_numpy(dtype=float)
    folds: list[dict[str, Any]] = []
    for fold_number, (fit_indices, eval_indices) in enumerate(
        TimeSeriesSplit(n_splits=cv_splits).split(X), start=1
    ):
        model = _make_estimator(
            algorithm,
            model_config,
            target_form,
            persistence_column,
            random_state,
        ).set_params(**best_params)
        model.fit(X.iloc[fit_indices], y[fit_indices])
        predicted = model.predict(X.iloc[eval_indices])
        evaluated = combined.iloc[eval_indices]
        actual = y[eval_indices]
        persistence = evaluated[persistence_column].to_numpy(dtype=float)
        dates = evaluated["target_date"]
        validation_fraction = float(
            dates.between(val_start, val_end, inclusive="both").mean()
        )
        group = (
            "mostly_validation"
            if validation_fraction > 0.5
            else "mostly_training"
        )
        folds.append(
            {
                "fold": fold_number,
                "training_start": combined.iloc[fit_indices][
                    "target_date"
                ].min().date().isoformat(),
                "training_end": combined.iloc[fit_indices][
                    "target_date"
                ].max().date().isoformat(),
                "evaluation_start": dates.min().date().isoformat(),
                "evaluation_end": dates.max().date().isoformat(),
                "validation_fraction": validation_fraction,
                "period_group": group,
                "rho": relative_mae(actual, predicted, persistence),
            }
        )

    group_rho: dict[str, dict[str, float | int | None]] = {}
    for group in ("mostly_training", "mostly_validation"):
        values = [fold["rho"] for fold in folds if fold["period_group"] == group]
        group_rho[group] = {
            "fold_count": len(values),
            "mean_rho": float(np.mean(values)) if values else None,
        }
    return {
        "folds": folds,
        "folds_with_rho_below_1": sum(fold["rho"] < 1 for fold in folds),
        "rho_by_period_group": group_rho,
        "random_state": random_state,
    }


def _subgroup_rho(
    validation: pd.DataFrame,
    predictions: np.ndarray,
    persistence_column: str,
) -> dict[str, dict[str, float]]:
    """Calcula rho descriptivo por régimen hídrico y tipo de día."""
    actual = validation["y_next"].to_numpy(dtype=float)
    persistence = validation[persistence_column].to_numpy(dtype=float)
    output: dict[str, dict[str, float]] = {}
    for column in ("hydro_regime", "tipo_dia"):
        groups: dict[str, float] = {}
        for category, indices in validation.groupby(column, sort=True).groups.items():
            positions = np.asarray(list(indices), dtype=int)
            groups[str(category)] = relative_mae(
                actual[positions],
                predictions[positions],
                persistence[positions],
            )
        output[column] = groups
    return output


def _choose_candidate(
    results: list[dict[str, Any]],
    tie_threshold: float,
) -> dict[str, Any]:
    """Escoge menor rho anual medio, desempata por el grupo más pequeño."""
    ordered = sorted(
        results,
        key=lambda result: result["summary"]["mean_year_rho"]["mean"],
    )
    best_score = ordered[0]["summary"]["mean_year_rho"]["mean"]
    tied = [
        result
        for result in ordered
        if result["summary"]["mean_year_rho"]["mean"] - best_score
        < tie_threshold
    ]
    winner = min(
        tied,
        key=lambda result: (
            len(result["feature_columns"]),
            result["summary"]["mean_year_rho"]["mean"],
        ),
    )
    return {
        "algorithm": winner["algorithm"],
        "feature_set": winner["feature_set"],
        "mean_annual_rho": winner["summary"]["mean_year_rho"]["mean"],
        "feature_count": len(winner["feature_columns"]),
        "tie_candidates": [
            {
                "feature_set": result["feature_set"],
                "mean_annual_rho": result["summary"]["mean_year_rho"]["mean"],
                "feature_count": len(result["feature_columns"]),
            }
            for result in tied
        ],
        "seed42_hyperparameters": winner["seed42_hyperparameters"],
        "reason": (
            "menor rho anual medio; entre los conjuntos a menos de "
            f"{tie_threshold:.2f} del mínimo, se eligió el de menos variables"
        ),
    }


def run_comparison(project_root: Path) -> dict[str, Any]:
    """Ejecuta búsquedas sobre train, evaluación sobre val y guarda resultados."""
    started_at = datetime.now(timezone.utc)
    config = yaml.safe_load(
        (project_root / "config" / "config.yaml").read_text(encoding="utf-8")
    )
    train_path = project_root / "data" / "processed" / "train.csv"
    validation_path = project_root / "data" / "processed" / "val.csv"
    train = _read_partition(train_path)
    validation = _read_partition(validation_path)

    train_end = pd.Timestamp(config["partitions"]["train"]["end"])
    val_start = pd.Timestamp(config["partitions"]["val"]["start"])
    val_end = pd.Timestamp(config["partitions"]["val"]["end"])
    if train["target_date"].max() != train_end:
        raise ValueError("train.csv no termina en el límite configurado.")
    if validation["target_date"].min() != val_start:
        raise ValueError("val.csv no empieza en el límite configurado.")
    if validation["target_date"].max() != val_end:
        raise ValueError("val.csv no termina en el límite configurado.")
    if train["target_date"].max() >= validation["target_date"].min():
        raise ValueError("Las fechas de train y val se solapan o están desordenadas.")

    protocol = config["model_comparison"]
    feature_sets = list(FEATURE_SETS)
    algorithms = list(MODEL_NAMES)
    seeds = [int(value) for value in protocol["random_states"]]
    target_form = protocol["target_form"]
    persistence_column = config["baselines"]["B1"]["persistence_column"]
    train_y = train["y_next"].to_numpy(dtype=float)
    mase_scale = float(np.mean(np.abs(np.diff(train_y))))
    if mase_scale <= 0 or not np.isfinite(mase_scale):
        raise ValueError("La escala de persistencia de train debe ser positiva.")

    feature_columns_by_set = {
        feature_set: _feature_columns(config, feature_set)
        for feature_set in feature_sets
    }
    for feature_set, columns in feature_columns_by_set.items():
        if persistence_column not in columns:
            raise ValueError(
                f"{feature_set} no contiene la columna de persistencia "
                f"{persistence_column!r}."
            )
        missing = set(columns).difference(train.columns) | set(columns).difference(
            validation.columns
        )
        if missing:
            raise ValueError(f"Faltan variables para {feature_set}: {sorted(missing)}.")
        if not np.isfinite(train[columns].to_numpy(dtype=float)).all():
            raise ValueError(f"train.csv contiene predictores no finitos en {feature_set}.")
        if not np.isfinite(validation[columns].to_numpy(dtype=float)).all():
            raise ValueError(f"val.csv contiene predictores no finitos en {feature_set}.")

    hgb_parameter_space = config["study_target"]["parameter_space"]
    model_configs = {
        "RF": protocol["models"]["RF"],
        "HGB": {
            **protocol["models"]["HGB"],
            "parameter_space": hgb_parameter_space,
        },
    }
    combined = pd.concat([train, validation], ignore_index=True).sort_values(
        "target_date", kind="stable"
    ).reset_index(drop=True)
    prediction_frame = pd.DataFrame(
        {
            "target_date": validation["target_date"].dt.strftime("%Y-%m-%d"),
            "y_true": validation["y_next"],
        }
    )
    results: list[dict[str, Any]] = []

    for algorithm, feature_set in product(algorithms, feature_sets):
        columns = feature_columns_by_set[feature_set]
        x_train = train[columns]
        x_val = validation[columns]
        seed_results: list[dict[str, Any]] = []
        seed42_params: dict[str, Any] | None = None

        for random_state in seeds:
            estimator = _make_estimator(
                algorithm,
                model_configs[algorithm],
                target_form,
                persistence_column,
                random_state,
            )
            search = tune_estimator(
                estimator=estimator,
                X_train=x_train,
                y_train=train_y,
                persistence_column=persistence_column,
                parameter_space=model_configs[algorithm]["parameter_space"],
                n_iter=int(protocol["n_iter"]),
                cv_splits=int(protocol["cv_splits"]),
                random_state=random_state,
            )
            predictions = search.predict(x_val)
            metrics = _validation_metrics(
                validation,
                predictions,
                persistence_column,
                mase_scale,
            )
            seed_results.append(
                {
                    "random_state": random_state,
                    "best_params": search.best_params_,
                    "train_cv_mean_rho": float(-search.best_score_),
                    "validation_metrics": metrics,
                }
            )
            prediction_frame[
                f"y_pred_{algorithm}_{feature_set}_seed{random_state}"
            ] = predictions
            if random_state == 42:
                seed42_params = search.best_params_

        if seed42_params is None:
            raise ValueError("La lista de semillas debe incluir 42.")
        rolling = _rolling_origin(
            combined=combined,
            feature_columns=columns,
            persistence_column=persistence_column,
            target_form=target_form,
            algorithm=algorithm,
            model_config=model_configs[algorithm],
            best_params=seed42_params,
            cv_splits=int(protocol["cv_splits"]),
            random_state=42,
            val_start=val_start,
            val_end=val_end,
        )
        results.append(
            {
                "algorithm": algorithm,
                "feature_set": feature_set,
                "feature_columns": columns,
                "feature_count": len(columns),
                "seed_results": seed_results,
                "summary": _summarize_seed_metrics(seed_results),
                "seed42_hyperparameters": seed42_params,
                "rolling_origin": rolling,
            }
        )

    candidates: dict[str, Any] = {}
    for algorithm in algorithms:
        eligible = [
            result for result in results if result["algorithm"] == algorithm
        ]
        candidate = _choose_candidate(
            eligible,
            float(protocol["tie_threshold_rho"]),
        )
        selected_result = next(
            result
            for result in eligible
            if result["feature_set"] == candidate["feature_set"]
        )
        seed42_prediction = prediction_frame[
            f"y_pred_{algorithm}_{candidate['feature_set']}_seed42"
        ].to_numpy(dtype=float)
        candidate["validation_rho_by_subgroup"] = _subgroup_rho(
            validation,
            seed42_prediction,
            persistence_column,
        )
        candidate["rolling_origin"] = selected_result["rolling_origin"]
        candidates[algorithm] = candidate

    mean_rho_below_one = sum(
        result["summary"]["rho"]["mean"] < 1 for result in results
    )
    individual_rho_below_one = sum(
        seed_result["validation_metrics"]["rho"] < 1
        for result in results
        for seed_result in result["seed_results"]
    )
    versions = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "pandas": importlib.metadata.version("pandas"),
        "scikit_learn": sklearn.__version__,
        "pyyaml": importlib.metadata.version("PyYAML"),
    }
    data_hashes = {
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
    }
    commit_hash = _commit_hash(project_root)
    experiment_date = date.today().isoformat()
    prediction_path = (
        project_root
        / "experiments"
        / "predictions"
        / f"compare_models_val_{experiment_date}.csv"
    )
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(prediction_path, index=False)

    experiment = {
        "date": experiment_date,
        "created_at_utc": started_at.isoformat(),
        "commit_hash": commit_hash,
        "versions": versions,
        "data": data_hashes,
        "protocol": {
            "target_form": target_form,
            "algorithms": {
                "RF": {
                    "estimator": "RandomForestRegressor",
                    "criterion": model_configs["RF"]["criterion"],
                    "objective_note": (
                        "Ajustado con squared_error y evaluado con MAE; "
                        "decisión de diseño por costo de cómputo."
                    ),
                    "parameter_space": model_configs["RF"]["parameter_space"],
                },
                "HGB": {
                    "estimator": "HistGradientBoostingRegressor",
                    "loss": model_configs["HGB"]["loss"],
                    "parameter_space_reused_from": "study_target.parameter_space",
                    "parameter_space": hgb_parameter_space,
                },
            },
            "feature_sets": feature_sets,
            "random_states": seeds,
            "n_iter_per_search": int(protocol["n_iter"]),
            "cv": f"TimeSeriesSplit(n_splits={protocol['cv_splits']}) solo sobre train",
            "scoring": "negative relative MAE (−rho) por pliegue",
            "selection": (
                "rho anual medio de 2023 y 2024 con igual peso, promediado "
                "entre semillas; tolerancia estricta de 0.02, preferir menos "
                "variables; parámetros congelados de semilla 42"
            ),
            "rolling_origin": (
                "train+val cronológico; parámetros elegidos en train, sin "
                "reajuste conjunto; folds clasificados por fracción de val"
            ),
        },
        "mase_scale_train_cop_kwh": mase_scale,
        "results": results,
        "candidates": candidates,
        "combinations_with_mean_rho_below_1": {
            "algorithm_feature_set_combinations": mean_rho_below_one,
            "algorithm_feature_set_total": len(results),
            "seed_runs": individual_rho_below_one,
            "seed_runs_total": len(results) * len(seeds),
        },
        "prediction_file": str(prediction_path.relative_to(project_root)),
    }
    experiments_dir = project_root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    result_path = experiments_dir / f"compare_models_{experiment_date}.json"
    result_path.write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    frozen = {
        "date": experiment_date,
        "commit_hash": commit_hash,
        "versions": versions,
        "data": data_hashes,
        "selection_rule": experiment["protocol"]["selection"],
        "candidates": {
            algorithm: {
                "algorithm": candidate["algorithm"],
                "feature_set": candidate["feature_set"],
                "hyperparameters": candidate["seed42_hyperparameters"],
                "target_form": target_form,
                "criterion": model_configs[algorithm].get("criterion"),
                "loss": model_configs[algorithm].get("loss"),
            }
            for algorithm, candidate in candidates.items()
        },
    }
    (experiments_dir / "frozen_candidates.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return experiment


def _format_experiment(experiment: dict[str, Any]) -> None:
    """Imprime métricas medias ± desviación y resúmenes rolling."""
    print(
        "| Algoritmo | Set | MAE | Mediana AE | rho global | rho 2023 | rho 2024 | "
        "rho anual medio | Top-30 | MAE sin top-30 | Rolling rho<1 |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for result in experiment["results"]:
        summary = result["summary"]

        def display(key: str, digits: int = 3) -> str:
            metric = summary[key]
            return f"{metric['mean']:.{digits}f} +/- {metric['std']:.{digits}f}"

        rolling = result["rolling_origin"]
        print(
            f"| {result['algorithm']} | {result['feature_set']} | "
            f"{display('mae_cop_kwh')} | "
            f"{display('median_absolute_error_cop_kwh')} | "
            f"{display('rho', 4)} | {display('rho_2023', 4)} | "
            f"{display('rho_2024', 4)} | "
            f"{display('mean_year_rho', 4)} | "
            f"{display('top_30_absolute_error_fraction', 4)} | "
            f"{display('mae_without_top_30_cop_kwh')} | "
            f"{rolling['folds_with_rho_below_1']}/"
            f"{len(rolling['folds'])} (semilla 42) |"
        )
    print("\nPliegues rolling-origin (fechas de objetivo):")
    for result in experiment["results"]:
        print(f"{result['algorithm']} {result['feature_set']}:")
        for fold in result["rolling_origin"]["folds"]:
            print(
                f"  pliegue {fold['fold']}: train {fold['training_start']} a "
                f"{fold['training_end']}; evaluacion "
                f"{fold['evaluation_start']} a {fold['evaluation_end']}; "
                f"ventana en val {fold['validation_fraction']:.1%}; "
                f"rho={fold['rho']:.4f} ({fold['period_group']})"
            )
        grouped = result["rolling_origin"]["rho_by_period_group"]
        for group, metrics in grouped.items():
            print(
                f"  {group}: {metrics['fold_count']} pliegues, "
                f"rho medio={metrics['mean_rho']}"
            )

    print("\nCandidatos congelados:")
    for algorithm, candidate in experiment["candidates"].items():
        print(
            f"  {algorithm}: {candidate['feature_set']}, "
            f"rho anual medio={candidate['mean_annual_rho']:.4f}; "
            f"parametros semilla 42={candidate['seed42_hyperparameters']}"
        )
    counts = experiment["combinations_with_mean_rho_below_1"]
    print(
        "Combinaciones algoritmo-set con rho global medio < 1: "
        f"{counts['algorithm_feature_set_combinations']}/"
        f"{counts['algorithm_feature_set_total']}; ejecuciones semilla "
        f"< 1: {counts['seed_runs']}/{counts['seed_runs_total']}."
    )
    print(
        "Guardado: experiments/compare_models_"
        f"{experiment['date']}.json, {experiment['prediction_file']} y "
        "experiments/frozen_candidates.json"
    )


def main() -> None:
    """Ejecuta comparación con train y val, sin leer otra partición."""
    root = Path(__file__).resolve().parents[2]
    _format_experiment(run_comparison(root))


if __name__ == "__main__":
    main()
