"""Compara formas del objetivo y pérdidas del gradient boosting."""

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
from sklearn.model_selection import TimeSeriesSplit

from src.evaluation.metrics import relative_mae, regression_metrics
from src.models.targets import TargetFormRegressor
from src.models.tune import tune_target_form


def _read_partition(path: Path) -> pd.DataFrame:
    """Carga una única partición, comprueba los campos y ordena temporalmente."""
    frame = pd.read_csv(path)
    needed = {"target_date", "y_next", "price_t", "year"}
    missing = needed.difference(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: faltan columnas {sorted(missing)}.")
    frame["target_date"] = pd.to_datetime(frame["target_date"], errors="raise")
    frame = frame.sort_values("target_date", kind="stable").reset_index(drop=True)
    if frame["target_date"].duplicated().any():
        raise ValueError(f"{path.name}: target_date duplicadas.")
    if not np.isfinite(frame["y_next"].to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name}: y_next tiene valores no finitos.")
    return frame


def _sha256(path: Path) -> str:
    """Calcula el SHA-256 de un archivo de entrada."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _commit_hash(project_root: Path) -> str:
    """Obtiene el identificador de commit registrado en el experimento."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _metrics_for_period(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persist: np.ndarray,
    mase_scale: float,
) -> dict[str, float]:
    """Calcula métricas de error y rho para un periodo."""
    metrics = regression_metrics(y_true, y_pred, mase_scale)
    metrics["rho"] = relative_mae(y_true, y_pred, y_persist)
    return metrics


def _validation_report(
    validation: pd.DataFrame,
    predictions: np.ndarray,
    persistence_column: str,
    mase_scale: float,
) -> dict[str, Any]:
    """Produce métricas globales, anuales y sensibilidad sin top-30 errores."""
    y_true = validation["y_next"].to_numpy(dtype=float)
    y_persist = validation[persistence_column].to_numpy(dtype=float)
    absolute_errors = np.abs(y_true - predictions)
    metrics = _metrics_for_period(y_true, predictions, y_persist, mase_scale)
    metrics["top_30_absolute_error_fraction"] = (
        float(np.sort(absolute_errors)[-30:].sum() / absolute_errors.sum())
        if absolute_errors.sum() > 0
        else 0.0
    )

    top_positions = np.argsort(absolute_errors, kind="stable")[-30:]
    retained = np.ones(len(validation), dtype=bool)
    retained[top_positions] = False
    metrics_without_top_30 = _metrics_for_period(
        y_true[retained],
        predictions[retained],
        y_persist[retained],
        mase_scale,
    )

    per_year: dict[str, dict[str, float]] = {}
    for year in (2023, 2024):
        mask = validation["target_date"].dt.year.to_numpy() == year
        if not mask.any():
            raise ValueError(f"val.csv no contiene observaciones del año {year}.")
        per_year[str(year)] = _metrics_for_period(
            y_true[mask], predictions[mask], y_persist[mask], mase_scale
        )

    return {
        "global": metrics,
        "by_year": per_year,
        "mean_year_rho": float(
            np.mean([per_year["2023"]["rho"], per_year["2024"]["rho"]])
        ),
        "without_top_30_errors": {
            "n": int(retained.sum()),
            "metrics": metrics_without_top_30,
        },
        "top_30_dates": [
            validation.iloc[position]["target_date"].date().isoformat()
            for position in sorted(top_positions, key=lambda p: absolute_errors[p], reverse=True)
        ],
    }


def _rolling_origin(
    combined: pd.DataFrame,
    feature_columns: list[str],
    persistence_column: str,
    target_form: str,
    loss: str,
    best_params: dict[str, Any],
    cv_splits: int,
    random_state: int,
) -> dict[str, Any]:
    """Evalúa cinco folds con parámetros fijados; no ajusta hiperparámetros."""
    X = combined[feature_columns]
    y = combined["y_next"].to_numpy(dtype=float)
    folds: list[dict[str, Any]] = []
    for fold_number, (fit_indices, eval_indices) in enumerate(
        TimeSeriesSplit(n_splits=cv_splits).split(X), start=1
    ):
        model = TargetFormRegressor(
            target_form=target_form,
            persistence_column=persistence_column,
            loss=loss,
            random_state=random_state,
            **best_params,
        )
        model.fit(X.iloc[fit_indices], y[fit_indices])
        y_pred = model.predict(X.iloc[eval_indices])
        y_persist = X.iloc[eval_indices][persistence_column].to_numpy(dtype=float)
        rho = relative_mae(y[eval_indices], y_pred, y_persist)
        folds.append(
            {
                "fold": fold_number,
                "start_target_date": combined.iloc[eval_indices][
                    "target_date"
                ].min().date().isoformat(),
                "end_target_date": combined.iloc[eval_indices][
                    "target_date"
                ].max().date().isoformat(),
                "rho": rho,
            }
        )
    return {
        "folds": folds,
        "folds_better_than_persistence": sum(fold["rho"] < 1 for fold in folds),
        "mean_rho": float(np.mean([fold["rho"] for fold in folds])),
    }


def _selection_summary(results: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Promedia rho anual sobre S0/S2 y aplica la regla de desempate."""
    pair_scores: dict[tuple[str, str], list[float]] = {}
    for result in results:
        pair = (result["target_form"], result["loss"])
        pair_scores.setdefault(pair, []).append(
            result["validation"]["mean_year_rho"]
        )
    if any(len(scores) != 2 for scores in pair_scores.values()):
        raise ValueError("Cada combinación target/loss debe tener resultados S0 y S2.")

    averaged = [
        {
            "target_form": pair[0],
            "loss": pair[1],
            "mean_rho_across_S0_S2": float(np.mean(scores)),
        }
        for pair, scores in pair_scores.items()
    ]
    averaged.sort(key=lambda result: result["mean_rho_across_S0_S2"])
    default_pair = ("level", "squared_error")
    default = next(
        (result for result in averaged
         if (result["target_form"], result["loss"]) == default_pair),
        None,
    )
    if default is None:
        raise ValueError("Falta la formulación declarada level/squared_error.")

    best = averaged[0]
    difference = best["mean_rho_across_S0_S2"] - default["mean_rho_across_S0_S2"]
    threshold = float(config["tie_threshold_rho"])
    if best["target_form"] != "level" or best["loss"] != "squared_error":
        if abs(difference) < threshold:
            winner_pair = default_pair
            reason = (
                f"la mejora frente a level/squared_error es menor que "
                f"{threshold:.2f}; se conserva la formulación declarada"
            )
        else:
            winner_pair = (best["target_form"], best["loss"])
            reason = "menor rho medio anual, promediado entre S0 y S2"
    else:
        next_best = averaged[1] if len(averaged) > 1 else None
        if (
            next_best is not None
            and next_best["mean_rho_across_S0_S2"]
            - best["mean_rho_across_S0_S2"]
            < threshold
        ):
            winner_pair = default_pair
            reason = (
                f"diferencia con la siguiente menor que {threshold:.2f}; "
                "se conserva la formulación declarada"
            )
        else:
            winner_pair = default_pair
            reason = "menor rho medio anual, promediado entre S0 y S2"

    winner_details = [
        result
        for result in results
        if (result["target_form"], result["loss"]) == winner_pair
    ]
    return {
        "pair_scores": averaged,
        "winner_target_form": winner_pair[0],
        "winner_loss": winner_pair[1],
        "winner_feature_sets": [result["feature_set"] for result in winner_details],
        "reason": reason,
        "tie_threshold_rho": threshold,
    }


def run_study(project_root: Path) -> dict[str, Any]:
    """Ajusta ocho búsquedas en train y evalúa solo con val."""
    started_at = datetime.now(timezone.utc)
    config_path = project_root / "config" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    train_path = project_root / "data" / "processed" / "train.csv"
    validation_path = project_root / "data" / "processed" / "val.csv"
    train = _read_partition(train_path)
    validation = _read_partition(validation_path)

    train_config = config["partitions"]["train"]
    val_config = config["partitions"]["val"]
    if train["target_date"].max() != pd.Timestamp(train_config["end"]):
        raise ValueError("train.csv no coincide con el límite configurado.")
    if validation["target_date"].min() != pd.Timestamp(val_config["start"]):
        raise ValueError("val.csv no coincide con el inicio configurado.")
    if validation["target_date"].max() != pd.Timestamp(val_config["end"]):
        raise ValueError("val.csv no coincide con el final configurado.")
    if train["target_date"].max() >= validation["target_date"].min():
        raise ValueError("train.csv y val.csv se solapan.")

    persistence_column = config["baselines"]["B1"]["persistence_column"]
    if persistence_column not in config["feature_groups"]["price"]:
        raise ValueError(
            "La columna que usa B1 no está en el grupo price: "
            f"{persistence_column!r}."
        )
    study = config["study_target"]
    all_results: list[dict[str, Any]] = []
    prediction_frame = pd.DataFrame(
        {
            "target_date": validation["target_date"].dt.strftime("%Y-%m-%d"),
            "y_true": validation["y_next"],
        }
    )
    combined = pd.concat([train, validation], ignore_index=True).sort_values(
        "target_date", kind="stable"
    ).reset_index(drop=True)
    mase_scale = float(
        np.mean(np.abs(np.diff(train["y_next"].to_numpy(dtype=float))))
    )

    for target_form, loss, feature_set in product(
        study["target_forms"], study["losses"], study["feature_sets"]
    ):
        group_names = config["ablation_sets"][feature_set]
        feature_columns = [
            column
            for group_name in group_names
            for column in config["feature_groups"][group_name]
        ]
        if persistence_column not in feature_columns:
            raise ValueError(
                f"{feature_set} no contiene la columna de persistencia "
                f"{persistence_column!r}."
            )
        missing = set(feature_columns).difference(train.columns) | set(
            feature_columns
        ).difference(validation.columns)
        if missing:
            raise ValueError(f"Faltan variables para {feature_set}: {sorted(missing)}.")

        X_train = train[feature_columns]
        y_train = train["y_next"].to_numpy(dtype=float)
        X_val = validation[feature_columns]
        parameter_space = study["parameter_space"]
        search = tune_target_form(
            X_train=X_train,
            y_train=y_train,
            target_form=target_form,
            loss=loss,
            persistence_column=persistence_column,
            parameter_space=parameter_space,
            n_iter=int(study["n_iter"]),
            cv_splits=int(study["cv_splits"]),
            random_state=int(study["random_state"]),
        )
        val_prediction = search.predict(X_val)
        report = _validation_report(
            validation,
            val_prediction,
            persistence_column,
            mase_scale,
        )
        rolling = _rolling_origin(
            combined=combined,
            feature_columns=feature_columns,
            persistence_column=persistence_column,
            target_form=target_form,
            loss=loss,
            best_params=search.best_params_,
            cv_splits=int(study["cv_splits"]),
            random_state=int(study["random_state"]),
        )

        key = f"{target_form}_{loss}_{feature_set}"
        prediction_frame[f"y_pred_{key}"] = val_prediction
        all_results.append(
            {
                "target_form": target_form,
                "loss": loss,
                "feature_set": feature_set,
                "feature_columns": feature_columns,
                "best_params": search.best_params_,
                "train_cv_mean_rho": float(-search.best_score_),
                "validation": report,
                "rolling_origin": rolling,
            }
        )

    selection = _selection_summary(all_results, study)
    predictions_dir = project_root / "experiments" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = predictions_dir / (
        f"study_target_val_{date.today().isoformat()}.csv"
    )
    prediction_frame.to_csv(prediction_path, index=False)

    experiment = {
        "date": date.today().isoformat(),
        "created_at_utc": started_at.isoformat(),
        "seed": int(config["seed"]),
        "random_state": int(study["random_state"]),
        "commit_hash": _commit_hash(project_root),
        "data": {
            "train_file": "data/processed/train.csv",
            "train_rows": len(train),
            "train_sha256": _sha256(train_path),
            "validation_file": "data/processed/val.csv",
            "validation_rows": len(validation),
            "validation_sha256": _sha256(validation_path),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "scikit_learn": sklearn.__version__,
            "pyyaml": importlib.metadata.version("PyYAML"),
        },
        "protocol": {
            "search": "RandomizedSearchCV",
            "cv": f"TimeSeriesSplit(n_splits={study['cv_splits']}) solo sobre train",
            "n_iter_per_search": int(study["n_iter"]),
            "scoring": "negative relative MAE (−rho) por pliegue",
            "target_forms": study["target_forms"],
            "losses": study["losses"],
            "feature_sets": study["feature_sets"],
            "parameter_space": study["parameter_space"],
            "persistence_column": persistence_column,
            "rolling_origin": (
                "train+val, TimeSeriesSplit; hiperparámetros elegidos sin reajuste"
            ),
        },
        "mase_scale_train_cop_kwh": mase_scale,
        "results": all_results,
        "selection": selection,
        "prediction_file": str(prediction_path.relative_to(project_root)),
    }
    experiments_dir = project_root / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    result_path = experiments_dir / f"study_target_{date.today().isoformat()}.json"
    result_path.write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return experiment


def _format_table(experiment: dict[str, Any]) -> None:
    """Imprime las ocho combinaciones y sus métricas de selección."""
    print(
        "| Objetivo | Pérdida | Set | MAE | RMSE | Mediana AE | "
        "ρ global | ρ 2023 | ρ 2024 | ρ medio anual | Top-30 error | "
        "MAE sin top 30 | Pliegues rolling ρ<1 |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for result in experiment["results"]:
        metrics = result["validation"]
        global_metrics = metrics["global"]
        folds = result["rolling_origin"]
        print(
            f"| {result['target_form']} | {result['loss']} | "
            f"{result['feature_set']} | "
            f"{global_metrics['mae_cop_kwh']:.3f} | "
            f"{global_metrics['rmse_cop_kwh']:.3f} | "
            f"{global_metrics['median_absolute_error_cop_kwh']:.3f} | "
            f"{global_metrics['rho']:.4f} | "
            f"{metrics['by_year']['2023']['rho']:.4f} | "
            f"{metrics['by_year']['2024']['rho']:.4f} | "
            f"{metrics['mean_year_rho']:.4f} | "
            f"{global_metrics['top_30_absolute_error_fraction']:.2%} | "
            f"{metrics['without_top_30_errors']['metrics']['mae_cop_kwh']:.3f} | "
            f"{folds['folds_better_than_persistence']}/5 |"
        )
    selection = experiment["selection"]
    print(
        "Ganador según la regla: "
        f"{selection['winner_target_form']} + {selection['winner_loss']}; "
        f"sets evaluados: {', '.join(selection['winner_feature_sets'])}. "
        f"Motivo: {selection['reason']}."
    )
    print("Promedios de ρ anual entre S0 y S2 por formulación:")
    for result in selection["pair_scores"]:
        print(
            f"  {result['target_form']} + {result['loss']}: "
            f"{result['mean_rho_across_S0_S2']:.4f}"
        )
    print(
        "Experimento guardado en "
        f"experiments/study_target_{experiment['date']}.json y "
        f"{experiment['prediction_file']}."
    )


def main() -> None:
    """Ejecuta el estudio comparativo sin acceder a test."""
    root = Path(__file__).resolve().parents[2]
    experiment = run_study(root)
    _format_table(experiment)


if __name__ == "__main__":
    main()
