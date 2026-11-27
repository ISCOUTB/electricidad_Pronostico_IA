"""Lógica de inferencia del prototipo, separada de Streamlit."""

from __future__ import annotations

import json
import __main__
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.project_config import load_project_config
from src.models.compare_models import _feature_columns
from src.models.export_model import MeanSeedRegressor
from src.models.targets import inverse_target


def _load_model(path: Path) -> Any:
    """Carga el artefacto cuyo export original registró la clase bajo __main__."""
    had_alias = hasattr(__main__, "MeanSeedRegressor")
    previous_alias = getattr(__main__, "MeanSeedRegressor", None)
    if not had_alias:
        __main__.MeanSeedRegressor = MeanSeedRegressor
    try:
        return joblib.load(path)
    finally:
        if had_alias:
            __main__.MeanSeedRegressor = previous_alias
        else:
            delattr(__main__, "MeanSeedRegressor")


def load_feature_frame(path: Path, feature_columns: list[str]) -> pd.DataFrame:
    """Lee exclusivamente las variables declaradas para el modelo."""
    frame = pd.read_csv(path, usecols=feature_columns)
    return frame.loc[:, feature_columns]


@dataclass
class AppLogic:
    """Carga artefactos y ofrece predicción, persistencia y rangos de entrenamiento."""

    model: Any
    model_card: dict[str, Any]
    config: dict[str, Any]
    feature_columns: list[str]
    persistence_column: str
    train_min: pd.Series
    train_max: pd.Series

    @classmethod
    def load(cls, project_root: Path) -> "AppLogic":
        """Carga el modelo exportado, su tarjeta y rangos de train más validación."""
        root = Path(project_root)
        config = load_project_config(root)
        card_path = root / "models" / "model_card.json"
        card = json.loads(card_path.read_text(encoding="utf-8"))
        feature_columns = list(card["variables_in_order"])
        if len(feature_columns) != 23:
            raise ValueError("model_card.json debe declarar las 23 variables de entrada.")
        configured_columns = _feature_columns(config, card["feature_set"])
        if feature_columns != configured_columns:
            raise ValueError(
                "El orden de variables de model_card.json no coincide con config.yaml."
            )
        forbidden = {"y_next", "target_date", *config["auxiliary_columns"]}
        if forbidden.intersection(feature_columns):
            raise ValueError("La tarjeta del modelo incluye columnas no predictoras.")

        model_path = root / card["artifact"]
        model = _load_model(model_path)
        persistence_column = config["baselines"]["B1"]["persistence_column"]
        if persistence_column not in feature_columns:
            raise ValueError("La variable de persistencia no está en el modelo.")

        partitions = [
            load_feature_frame(
                root / "data" / "processed" / f"{name}.csv",
                feature_columns,
            )
            for name in ("train", "val")
        ]
        fit_ranges = pd.concat(partitions, ignore_index=True).apply(
            pd.to_numeric, errors="raise"
        )
        values = fit_ranges.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Train o validación contiene predictores no finitos.")

        return cls(
            model=model,
            model_card=card,
            config=config,
            feature_columns=feature_columns,
            persistence_column=persistence_column,
            train_min=fit_ranges.min(),
            train_max=fit_ranges.max(),
        )

    def _ordered_frame(self, row: pd.Series | dict[str, Any]) -> pd.DataFrame:
        """Valida una fila y construye X en el orden de la tarjeta del modelo."""
        values = pd.Series(row)
        missing = [column for column in self.feature_columns if column not in values]
        if missing:
            raise ValueError(f"Faltan variables: {missing}.")
        ordered = pd.DataFrame(
            [[values[column] for column in self.feature_columns]],
            columns=self.feature_columns,
        ).apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(ordered.to_numpy(dtype=float)).all():
            raise ValueError("Cada variable debe ser numérica y finita.")
        return ordered

    def predict_frame(self, rows: pd.DataFrame) -> np.ndarray:
        """Predice precios y aplica la inversa del objetivo delta del modelo."""
        missing = [column for column in self.feature_columns if column not in rows]
        if missing:
            raise ValueError(f"Faltan variables: {missing}.")
        ordered = rows.loc[:, self.feature_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        matrix = ordered.to_numpy(dtype=float)
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError("Las variables deben ser numéricas y finitas.")

        target_form = self.model_card["target_form"]
        if target_form == "delta":
            members = getattr(self.model, "models", None)
            if not members or any(not hasattr(member, "model_") for member in members):
                raise ValueError("El artefacto no expone los estimadores delta esperados.")
            if len(members) != len(self.model_card["seeds"]):
                raise ValueError("La cantidad de estimadores no coincide con la tarjeta.")
            delta_hat = np.mean(
                np.stack(
                    [member.model_.predict(ordered) for member in members],
                    axis=0,
                ),
                axis=0,
            )
            prediction = inverse_target(
                delta_hat,
                ordered,
                target_form=target_form,
                persistence_column=self.persistence_column,
            )
        else:
            prediction = np.asarray(self.model.predict(ordered), dtype=float).reshape(-1)
        if not np.isfinite(prediction).all():
            raise ValueError("El modelo produjo predicciones no finitas.")
        return prediction

    def predict_next(self, row: pd.Series | dict[str, Any]) -> float:
        """Devuelve el pronóstico del día siguiente en COP/kWh."""
        return float(self.predict_frame(self._ordered_frame(row))[0])

    def persistence(self, row: pd.Series | dict[str, Any]) -> float:
        """Devuelve B1, el precio observado en t."""
        return float(self._ordered_frame(row)[self.persistence_column].iloc[0])

    def out_of_range(
        self, row: pd.Series | dict[str, Any]
    ) -> dict[str, dict[str, float]]:
        """Indica las variables fuera del mínimo y máximo de train más validación."""
        ordered = self._ordered_frame(row).iloc[0]
        return {
            column: {
                "value": float(value),
                "min": float(self.train_min[column]),
                "max": float(self.train_max[column]),
            }
            for column, value in ordered.items()
            if value < self.train_min[column] or value > self.train_max[column]
        }
