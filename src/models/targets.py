"""Transformaciones reversibles entre nivel de precio y cambio frente a persistencia."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.utils.validation import check_is_fitted


TARGET_FORMS = ("level", "delta")


def _persistence_values(
    X: Any, persistence_column: str
) -> np.ndarray:
    """Extrae del conjunto de predictores la serie que usa B1."""
    if hasattr(X, "columns"):
        if persistence_column not in X.columns:
            raise ValueError(
                f"No se encontró la columna de persistencia {persistence_column!r}."
            )
        values = X[persistence_column]
    elif isinstance(X, dict):
        if persistence_column not in X:
            raise ValueError(
                f"No se encontró la columna de persistencia {persistence_column!r}."
            )
        values = X[persistence_column]
    else:
        raise TypeError("X debe conservar nombres de columnas para identificar B1.")
    result = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError("La columna de persistencia contiene valores no finitos.")
    return result


def transform_target(
    y_next: Any,
    X: Any,
    target_form: str,
    persistence_column: str,
) -> np.ndarray:
    """Transforma y_next a nivel o cambio respecto al precio observado en t."""
    if target_form not in TARGET_FORMS:
        raise ValueError(f"Forma de objetivo desconocida: {target_form!r}.")
    values = np.asarray(y_next, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("El objetivo contiene valores no finitos.")
    if target_form == "level":
        return values.copy()
    persistence = _persistence_values(X, persistence_column)
    if values.shape != persistence.shape:
        raise ValueError("El objetivo y la serie de persistencia tienen distinto tamaño.")
    return values - persistence


def inverse_target(
    prediction: Any,
    X: Any,
    target_form: str,
    persistence_column: str,
) -> np.ndarray:
    """Reconstruye la predicción de precio en COP/kWh."""
    if target_form not in TARGET_FORMS:
        raise ValueError(f"Forma de objetivo desconocida: {target_form!r}.")
    values = np.asarray(prediction, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("La predicción transformada contiene valores no finitos.")
    if target_form == "level":
        return values.copy()
    persistence = _persistence_values(X, persistence_column)
    if values.shape != persistence.shape:
        raise ValueError("La predicción y la serie de persistencia tienen distinto tamaño.")
    return values + persistence


class TargetFormRegressor(RegressorMixin, BaseEstimator):
    """Envuelve HistGradientBoostingRegressor y devuelve siempre nivel de precio."""

    def __init__(
        self,
        target_form: str = "level",
        persistence_column: str = "price_t",
        loss: str = "squared_error",
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        random_state: int | None = None,
    ) -> None:
        self.target_form = target_form
        self.persistence_column = persistence_column
        self.loss = loss
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "TargetFormRegressor":
        if self.target_form not in TARGET_FORMS:
            raise ValueError(f"Forma de objetivo desconocida: {self.target_form!r}.")
        transformed = transform_target(
            y, X, self.target_form, self.persistence_column
        )
        self.model_ = HistGradientBoostingRegressor(
            loss=self.loss,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
        )
        self.model_.fit(X, transformed)
        self.n_features_in_ = self.model_.n_features_in_
        if hasattr(self.model_, "feature_names_in_"):
            self.feature_names_in_ = self.model_.feature_names_in_
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "model_")
        transformed = self.model_.predict(X)
        return inverse_target(
            transformed, X, self.target_form, self.persistence_column
        )


class TargetFormRandomForestRegressor(RegressorMixin, BaseEstimator):
    """Envuelve RandomForestRegressor y devuelve siempre nivel de precio."""

    def __init__(
        self,
        target_form: str = "delta",
        persistence_column: str = "price_t",
        n_estimators: int = 100,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.target_form = target_form
        self.persistence_column = persistence_column
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "TargetFormRandomForestRegressor":
        if self.target_form not in TARGET_FORMS:
            raise ValueError(f"Forma de objetivo desconocida: {self.target_form!r}.")
        transformed = transform_target(
            y, X, self.target_form, self.persistence_column
        )
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.model_.fit(X, transformed)
        self.n_features_in_ = self.model_.n_features_in_
        if hasattr(self.model_, "feature_names_in_"):
            self.feature_names_in_ = self.model_.feature_names_in_
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "model_")
        transformed = self.model_.predict(X)
        return inverse_target(
            transformed, X, self.target_form, self.persistence_column
        )
