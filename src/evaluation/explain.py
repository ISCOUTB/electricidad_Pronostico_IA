"""Importancia por permutación de HGB-S1 sobre validación."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml

from src.models.compare_models import _read_partition
from src.models.final_test import _fit_candidate, _load_inputs


PERMUTATION_REPETITIONS = 10
PERMUTATION_SEED = 42
GROUPS = ("price", "demand", "calendar", "hydro")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_explain(project_root: Path) -> dict[str, Any]:
    config, frozen = _load_inputs(project_root)
    train_path = project_root / "data" / "processed" / "train.csv"
    val_path = project_root / "data" / "processed" / "val.csv"
    output_path = (
        project_root
        / "experiments"
        / f"permutation_importance_{date.today().isoformat()}_v2.json"
    )
    if output_path.exists():
        raise FileExistsError(f"No se sobrescribe un artefacto existente: {output_path}")
    train = _read_partition(train_path)
    validation = _read_partition(val_path)
    train_columns = {
        column for group in GROUPS for column in config["feature_groups"][group]
    }
    if not train_columns.issubset(train.columns) or not train_columns.issubset(
        validation.columns
    ):
        raise ValueError("Faltan columnas de S1 en train.csv o val.csv.")
    if "y_next" in train_columns:
        raise ValueError("y_next no puede formar parte de las variables de entrada.")

    frozen_candidate = frozen["candidates"]["HGB"]
    feature_columns = [
        column
        for group in config["ablation_sets"]["S1"]
        for column in config["feature_groups"][group]
    ]
    if feature_columns != [
        column for group in GROUPS for column in config["feature_groups"][group]
    ]:
        raise ValueError("El orden de S1 no coincide con los grupos declarados.")

    model = _fit_candidate(
        "HGB",
        frozen_candidate,
        config,
        train[feature_columns],
        train["y_next"].to_numpy(dtype=float),
        random_state=PERMUTATION_SEED,
    )
    X_validation = validation[feature_columns].copy()
    y_validation = validation["y_next"].to_numpy(dtype=float)
    baseline_prediction = model.predict(X_validation)
    baseline_mae = float(np.mean(np.abs(y_validation - baseline_prediction)))
    rng = np.random.default_rng(PERMUTATION_SEED)
    importance: dict[str, Any] = {}
    persistence_column = config["baselines"]["B1"]["persistence_column"]

    for group in GROUPS:
        columns = list(config["feature_groups"][group])
        permuted_columns = [
            column
            for column in columns
            if not (group == "price" and column == persistence_column)
        ]
        if not permuted_columns:
            raise ValueError(f"El grupo {group!r} no tiene variables permutables.")
        increases: list[float] = []
        for _ in range(PERMUTATION_REPETITIONS):
            permutation = rng.permutation(len(X_validation))
            permuted = X_validation.copy()
            permuted.loc[:, permuted_columns] = X_validation.iloc[permutation][
                permuted_columns
            ].to_numpy()
            shuffled_prediction = model.predict(permuted)
            shuffled_mae = float(
                np.mean(np.abs(y_validation - shuffled_prediction))
            )
            increases.append(shuffled_mae - baseline_mae)
        values = np.asarray(increases, dtype=float)
        importance[group] = {
            "columns": permuted_columns,
            "fixed_columns": (
                [persistence_column] if group == "price" else []
            ),
            "mae_increase_cop_kwh": {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "repetitions": increases,
            },
        }

    variable_importance: dict[str, dict[str, Any]] = {}
    variable_columns = {
        "price": [
            column
            for column in config["feature_groups"]["price"]
            if column != persistence_column
        ],
        "hydro": list(config["feature_groups"]["hydro"]),
    }
    for group, columns in variable_columns.items():
        variable_importance[group] = {}
        for column in columns:
            increases = []
            for _ in range(PERMUTATION_REPETITIONS):
                permutation = rng.permutation(len(X_validation))
                permuted = X_validation.copy()
                permuted[column] = X_validation.iloc[permutation][column].to_numpy()
                shuffled_prediction = model.predict(permuted)
                increases.append(
                    float(
                        np.mean(np.abs(y_validation - shuffled_prediction))
                        - baseline_mae
                    )
                )
            values = np.asarray(increases, dtype=float)
            variable_importance[group][column] = {
                "mae_increase_cop_kwh": {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "repetitions": increases,
                }
            }

    top_price_features = sorted(
        variable_importance["price"],
        key=lambda column: variable_importance["price"][column][
            "mae_increase_cop_kwh"
        ]["mean"],
        reverse=True,
    )[:3]
    result = {
        "date": date.today().isoformat(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "validation only",
        "fit_dataset": "train only",
        "model": "HGB-S1",
        "target_form": frozen_candidate["target_form"],
        "loss": frozen_candidate["loss"],
        "hyperparameters": frozen_candidate["hyperparameters"],
        "seed": PERMUTATION_SEED,
        "repetitions": PERMUTATION_REPETITIONS,
        "metric": "aumento del MAE (MAE permutado - MAE original), COP/kWh",
        "anchor": {
            "column": persistence_column,
            "permuted": False,
            "explanation": (
                "El modelo predice el cambio y reconstruye el nivel sumando "
                "esta columna; se mantiene en su fila original."
            ),
        },
        "baseline_validation_mae_cop_kwh": baseline_mae,
        "feature_groups": importance,
        "feature_importance": {
            "hydro": variable_importance["hydro"],
            "price_top_3_without_anchor": {
                column: variable_importance["price"][column]
                for column in top_price_features
            },
            "price_ranked_without_anchor": [
                {
                    "column": column,
                    **variable_importance["price"][column],
                }
                for column in sorted(
                    variable_importance["price"],
                    key=lambda item: variable_importance["price"][item][
                        "mae_increase_cop_kwh"
                    ]["mean"],
                    reverse=True,
                )
            ],
        },
        "data": {
            "train_sha256": _sha256(train_path),
            "val_sha256": _sha256(val_path),
            "train_rows": len(train),
            "val_rows": len(validation),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "scikit_learn": sklearn.__version__,
            "pyyaml": importlib.metadata.version("PyYAML"),
        },
    }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = run_explain(root)
    print(
        f"Importancia agrupada guardada: "
        f"experiments/permutation_importance_{result['date']}_v2.json"
    )
    for group, values in result["feature_groups"].items():
        summary = values["mae_increase_cop_kwh"]
        print(
            f"{group}: aumento MAE medio={summary['mean']:.4f} "
            f"+/- {summary['std']:.4f} COP/kWh"
        )


if __name__ == "__main__":
    main()
