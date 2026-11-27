"""Exporta HGB-S1 y reproduce predicciones guardadas usando solo X de test."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.models.compare_models import _feature_columns, _read_partition
from src.models.final_test import (
    EXPECTED_SEEDS,
    _combine_fit_partitions,
    _fit_candidate,
    _load_inputs,
)


REPRODUCTION_TOLERANCE = 1e-9


class MeanSeedRegressor:
    """Promedia las predicciones de los modelos HGB ajustados con semillas fijas."""

    def __init__(self, models: list[Any], feature_columns: list[str]) -> None:
        self.models = models
        self.feature_columns = feature_columns

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        missing = set(self.feature_columns).difference(X.columns)
        if missing:
            raise ValueError(f"Faltan variables para el modelo: {sorted(missing)}")
        ordered = X.loc[:, self.feature_columns]
        predictions = [model.predict(ordered) for model in self.models]
        return np.mean(np.stack(predictions), axis=0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _commit_hash(project_root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _read_test_variables(
    test_csv: Path,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Lee exclusivamente columnas S1; nunca solicita target_date ni y_next."""
    variables = pd.read_csv(test_csv, usecols=feature_columns)
    if set(variables.columns) != set(feature_columns):
        raise ValueError("test.csv no contiene exactamente las variables S1 esperadas.")
    variables = variables.loc[:, feature_columns]
    numeric = variables.to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Las variables de test contienen valores no finitos.")
    return variables


def export_model(project_root: Path) -> dict[str, Any]:
    config, frozen = _load_inputs(project_root)
    experiments = project_root / "experiments"
    final_runs = sorted(experiments.glob("final_test_*.json"))
    if len(final_runs) != 1:
        raise ValueError(f"Se esperaba un único resultado final; hay {len(final_runs)}.")
    run_date = final_runs[0].stem.removeprefix("final_test_")
    final_result = json.loads(final_runs[0].read_text(encoding="utf-8"))
    prediction_path = experiments / "predictions" / f"final_test_{run_date}.csv"
    model_dir = project_root / "models"
    model_path = model_dir / "hgb_s1_final.joblib"
    card_path = model_dir / "model_card.json"
    temporary_model_path = model_dir / ".hgb_s1_final.joblib.tmp"
    for path in (model_path, card_path, temporary_model_path):
        if path.exists():
            raise FileExistsError(f"No se sobrescribe un artefacto existente: {path}")

    train_path = project_root / "data" / "processed" / "train.csv"
    validation_path = project_root / "data" / "processed" / "val.csv"
    train = _read_partition(train_path)
    validation = _read_partition(validation_path)
    fit_frame = _combine_fit_partitions(train, validation)
    feature_columns = _feature_columns(config, "S1")
    candidate = frozen["candidates"]["HGB"]
    saved_parameters = final_result["results"]["HGB-S1"]["parameters"]
    if feature_columns != saved_parameters["feature_columns"]:
        raise ValueError("El orden de las variables no coincide con el congelado.")
    if candidate["hyperparameters"] != saved_parameters["hyperparameters"]:
        raise ValueError("Los hiperparámetros no coinciden con el resultado congelado.")
    if "y_next" in feature_columns or "target_date" in feature_columns:
        raise ValueError("La etiqueta y las fechas no pueden ser variables del modelo.")
    y_fit = fit_frame["y_next"].to_numpy(dtype=float)

    fitted_models = [
        _fit_candidate(
            "HGB",
            candidate,
            config,
            fit_frame[feature_columns],
            y_fit,
            random_state=seed,
        )
        for seed in EXPECTED_SEEDS
    ]
    exported_model = MeanSeedRegressor(fitted_models, feature_columns)
    test_path = project_root / "data" / "processed" / "test.csv"
    test_features = _read_test_variables(test_path, feature_columns)
    predictions_path = experiments / "predictions" / f"final_test_{run_date}.csv"
    saved_predictions = pd.read_csv(
        predictions_path,
        usecols=["target_date", "pred_HGB-S1"],
    )
    saved_dates = pd.to_datetime(saved_predictions["target_date"], errors="raise")
    if len(saved_dates) != len(test_features) or saved_dates.duplicated().any():
        raise ValueError("Las filas de test no se alinean con predicciones guardadas.")
    if not saved_dates.is_monotonic_increasing:
        raise ValueError("Las predicciones guardadas no están en orden cronológico.")
    expected_dates = pd.date_range(saved_dates.iloc[0], saved_dates.iloc[-1], freq="D")
    if not saved_dates.reset_index(drop=True).equals(
        pd.Series(expected_dates, name="target_date")
    ):
        raise ValueError("Las fechas guardadas no forman una secuencia diaria completa.")

    original_prediction = saved_predictions["pred_HGB-S1"].to_numpy(dtype=float)
    prediction = exported_model.predict(test_features)
    if not np.allclose(
        prediction,
        original_prediction,
        rtol=0.0,
        atol=REPRODUCTION_TOLERANCE,
    ):
        max_difference = float(np.max(np.abs(prediction - original_prediction)))
        raise ValueError(
            "El modelo exportado no reproduce las predicciones guardadas "
            f"(diferencia absoluta máxima={max_difference:.3g})."
        )

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(exported_model, temporary_model_path)
    loaded_model = joblib.load(temporary_model_path)
    reloaded_predictions = loaded_model.predict(test_features)
    if not np.allclose(
        reloaded_predictions,
        original_prediction,
        rtol=0.0,
        atol=REPRODUCTION_TOLERANCE,
    ):
        temporary_model_path.unlink(missing_ok=True)
        raise ValueError("El artefacto joblib no reproduce las predicciones guardadas.")
    temporary_model_path.replace(model_path)

    result = {
        "model": "HGB-S1",
        "artifact": str(model_path.relative_to(project_root)),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_set": "S1",
        "variables_in_order": feature_columns,
        "target_form": candidate["target_form"],
        "loss": candidate["loss"],
        "hyperparameters": candidate["hyperparameters"],
        "seeds": list(EXPECTED_SEEDS),
        "training": {
            "files": ["data/processed/train.csv", "data/processed/val.csv"],
            "rows": len(fit_frame),
            "train_sha256": _sha256(train_path),
            "val_sha256": _sha256(validation_path),
        },
        "commit_hash": _commit_hash(project_root),
        "versions": {
            "python": platform.python_version(),
            "numpy": importlib.metadata.version("numpy"),
            "pandas": importlib.metadata.version("pandas"),
            "scikit_learn": sklearn.__version__,
            "joblib": importlib.metadata.version("joblib"),
        },
        "test_reproduction": {
            "saved_predictions": str(predictions_path.relative_to(project_root)),
            "rows": len(test_features),
            "test_columns_read": feature_columns,
            "target_read": False,
            "tolerance_absolute": REPRODUCTION_TOLERANCE,
            "reproduced": True,
        },
    }
    card_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = export_model(root)
    print(f"Modelo exportado: {result['artifact']}")
    print(
        "Reproducción verificada sin leer y_next: "
        f"{result['test_reproduction']['reproduced']} "
        f"(tolerancia absoluta {REPRODUCTION_TOLERANCE:g})."
    )


if __name__ == "__main__":
    main()
