"""Ajuste de hiperparámetros por rho relativo en pliegues temporales."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src.evaluation.metrics import relative_mae
from src.models.targets import TargetFormRegressor


def make_relative_mae_scorer(
    persistence_column: str,
) -> Callable[[Any, pd.DataFrame, np.ndarray], float]:
    """Crea scorer que devuelve −rho usando persistencia del mismo pliegue."""
    if not persistence_column:
        raise ValueError("Se requiere la columna que define la persistencia.")

    def scorer(estimator: Any, X: pd.DataFrame, y_true: np.ndarray) -> float:
        if persistence_column not in X.columns:
            raise ValueError(
                f"Falta la columna de persistencia {persistence_column!r}."
            )
        y_pred = estimator.predict(X)
        return -relative_mae(y_true, y_pred, X[persistence_column].to_numpy())

    return scorer


def tune_target_form(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    target_form: str,
    loss: str,
    persistence_column: str,
    parameter_space: dict[str, Any],
    n_iter: int,
    cv_splits: int,
    random_state: int,
) -> RandomizedSearchCV:
    """Ajusta una forma/pérdida usando solo el train y el mismo scorer."""
    estimator = TargetFormRegressor(
        target_form=target_form,
        persistence_column=persistence_column,
        loss=loss,
        random_state=random_state,
    )
    return tune_estimator(
        estimator=estimator,
        X_train=X_train,
        y_train=y_train,
        persistence_column=persistence_column,
        parameter_space=parameter_space,
        n_iter=n_iter,
        cv_splits=cv_splits,
        random_state=random_state,
    )


def tune_estimator(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    persistence_column: str,
    parameter_space: dict[str, Any],
    n_iter: int,
    cv_splits: int,
    random_state: int,
) -> RandomizedSearchCV:
    """Ajusta cualquier estimador compatible con el scorer relativo temporal."""
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_space,
        n_iter=n_iter,
        scoring=make_relative_mae_scorer(persistence_column),
        cv=TimeSeriesSplit(n_splits=cv_splits),
        random_state=random_state,
        n_jobs=1,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def fit_frozen_estimator(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    parameters: dict[str, Any],
) -> Any:
    """Ajusta un estimador con parámetros congelados, sin volver a buscar."""
    fitted = estimator.set_params(**parameters)
    fitted.fit(X_train, y_train)
    return fitted
