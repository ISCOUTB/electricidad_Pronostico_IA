"""Evalúa un conjunto de variables HGB congelado solo con train y validación."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.project_config import load_project_config
from src.evaluation.metrics import relative_mae
from src.models.compare_models import _feature_columns
from src.models.targets import TargetFormRegressor
from src.models.tune import fit_frozen_estimator


def run_what_if(project_root: Path, feature_set: str) -> dict[str, Any]:
    """Ajusta HGB-S1 congelado en train y calcula rho en validación."""
    if feature_set not in ("S0", "S1", "S2"):
        raise ValueError("El conjunto debe ser S0, S1 o S2.")
    started = time.perf_counter()
    config = load_project_config(project_root)
    frozen_path = project_root / "experiments" / "frozen_candidates.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    candidate = frozen["candidates"]["HGB"]
    if candidate["target_form"] != "delta" or candidate["loss"] != "absolute_error":
        raise ValueError("El candidato congelado no corresponde a HGB/delta/MAE.")

    feature_columns = _feature_columns(config, feature_set)
    persistence_column = config["baselines"]["B1"]["persistence_column"]
    train_path = project_root / "data" / "processed" / "train.csv"
    val_path = project_root / "data" / "processed" / "val.csv"
    train = pd.read_csv(
        train_path,
        usecols=[*feature_columns, "y_next"],
    )
    validation = pd.read_csv(
        val_path,
        usecols=[*feature_columns, "y_next", "target_date"],
    )
    train_x = train.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
    val_x = validation.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
    train_y = pd.to_numeric(train["y_next"], errors="raise").to_numpy(dtype=float)
    val_y = pd.to_numeric(validation["y_next"], errors="raise").to_numpy(dtype=float)
    persistence = val_x[persistence_column].to_numpy(dtype=float)
    dates = pd.to_datetime(validation["target_date"], errors="raise")

    estimator = TargetFormRegressor(
        target_form=candidate["target_form"],
        persistence_column=persistence_column,
        loss=candidate["loss"],
        random_state=int(config["seed"]),
    )
    fitted = fit_frozen_estimator(
        estimator,
        train_x,
        train_y,
        candidate["hyperparameters"],
    )
    prediction = fitted.predict(val_x)
    year_values = dates.dt.year.to_numpy()
    yearly = {
        year: relative_mae(
            val_y[year_values == year],
            prediction[year_values == year],
            persistence[year_values == year],
        )
        for year in (2023, 2024)
    }
    return {
        "feature_set": feature_set,
        "rho_global": relative_mae(val_y, prediction, persistence),
        "rho_2023": yearly[2023],
        "rho_2024": yearly[2024],
        "rho_mean_annual": float(np.mean(list(yearly.values()))),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    """Ejecuta la evaluación de sensibilidad solicitada."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=("S0", "S1", "S2"), required=True)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = run_what_if(root, arguments.set)
    print("No se re-buscaron hiperparametros; S0 puede diferir un poco de 0,9873.")
    print(f"Conjunto: {result['feature_set']}")
    print(f"rho global: {result['rho_global']:.4f}")
    print(f"rho 2023: {result['rho_2023']:.4f}")
    print(f"rho 2024: {result['rho_2024']:.4f}")
    print(f"rho anual medio: {result['rho_mean_annual']:.4f}")
    print(f"Tiempo: {result['elapsed_seconds']:.2f} segundos")


if __name__ == "__main__":
    main()
