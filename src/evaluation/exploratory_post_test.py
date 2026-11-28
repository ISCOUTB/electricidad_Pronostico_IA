"""Análisis exploratorio post hoc sobre las predicciones ya evaluadas."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import holidays
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
BLOCK_LENGTH_DAYS = 14
TRANSITIONS = ("lab→lab", "lab→no lab", "no lab→lab", "no lab→no lab")
MODEL_COLUMNS = {
    "B1": "persistencia",
    "HGB-S1": "pred_HGB-S1",
    "RF-S1": "pred_RF-S1",
}
DIRECTION_NAMES = ("baja", "estable", "sube")


def _require_new(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"No se sobrescribe un artefacto existente: {path}")


def _read_saved_predictions(project_root: Path) -> pd.DataFrame:
    prediction_paths = sorted(
        (project_root / "experiments" / "predictions").glob("final_test_*.csv")
    )
    if len(prediction_paths) != 1:
        raise ValueError(
            f"Se esperaba un único archivo de predicción final; hay {len(prediction_paths)}."
        )
    predictions = pd.read_csv(
        prediction_paths[0],
        usecols=[
            "target_date",
            "y_real",
            "persistencia",
            "pred_HGB-S1",
            "pred_RF-S1",
            "tipo_dia",
        ],
        parse_dates=["target_date"],
    )
    if predictions["target_date"].duplicated().any():
        raise ValueError("Las predicciones finales tienen target_date duplicadas.")
    return predictions


def calculate_tau(train: pd.DataFrame) -> float:
    """Calcula τ solo con cambios diarios observados en entrenamiento."""
    changes = (
        pd.to_numeric(train["y_next"], errors="raise")
        - pd.to_numeric(train["price_t"], errors="raise")
    ).abs()
    return float(changes.median())


def classify_direction(change: pd.Series | np.ndarray, tau: float) -> np.ndarray:
    values = np.asarray(change, dtype=float)
    return np.where(values > tau, "sube", np.where(values < -tau, "baja", "estable"))


def is_non_working(day: pd.Timestamp, colombia_holidays: Any) -> bool:
    return bool(day.dayofweek >= 5 or day.date() in colombia_holidays)


def add_transition_and_changes(
    predictions: pd.DataFrame,
    test: pd.DataFrame,
    tau: float,
) -> pd.DataFrame:
    test_dates = test[
        ["target_date", "y_next", "price_t", "target_is_non_working"]
    ].copy()
    test_dates["target_date"] = pd.to_datetime(
        test_dates["target_date"], errors="raise"
    )
    frame = predictions.merge(
        test_dates,
        on="target_date",
        how="left",
        validate="one_to_one",
    )
    if frame.isna().any().any():
        raise ValueError(
            "No todas las predicciones tienen una fila correspondiente en test.csv."
        )
    if not np.allclose(
        frame["y_real"].to_numpy(dtype=float),
        frame["y_next"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("y_real no coincide con y_next de test.csv.")

    frame["t_date"] = frame["target_date"] - pd.Timedelta(days=1)
    years = sorted(
        set(frame["t_date"].dt.year.tolist())
        | set(frame["target_date"].dt.year.tolist())
    )
    colombia_holidays = holidays.country_holidays("CO", years=years)
    t_status = [
        "no lab" if is_non_working(day, colombia_holidays) else "lab"
        for day in frame["t_date"]
    ]
    t1_status = [
        "no lab" if is_non_working(day, colombia_holidays) else "lab"
        for day in frame["target_date"]
    ]
    frame["t_status"] = t_status
    frame["t1_status"] = t1_status
    frame["transicion"] = [
        f"{t_status_i}→{t1_status_i}"
        for t_status_i, t1_status_i in zip(t_status, t1_status)
    ]

    dataset_t1_status = np.where(
        frame["target_is_non_working"].astype(bool),
        "no lab",
        "lab",
    )
    if not np.array_equal(np.asarray(t1_status), dataset_t1_status):
        raise ValueError(
            "La clasificación de t+1 no coincide con target_is_non_working de test.csv."
        )
    dataset_tipo_dia = np.where(
        frame["tipo_dia"].astype(str).eq("no_laboral"),
        "no lab",
        "lab",
    )
    if not np.array_equal(np.asarray(t1_status), dataset_tipo_dia):
        raise ValueError(
            "La clasificación de t+1 no coincide con tipo_dia de las predicciones."
        )

    frame["cambio_real"] = (
        pd.to_numeric(frame["y_real"], errors="raise")
        - pd.to_numeric(frame["price_t"], errors="raise")
    )
    for model_name, prediction_column in MODEL_COLUMNS.items():
        frame[f"cambio_{model_name}"] = (
            pd.to_numeric(frame[prediction_column], errors="raise")
            - pd.to_numeric(frame["price_t"], errors="raise")
        )
        if model_name == "B1":
            frame["direccion_B1"] = np.full(len(frame), "estable", dtype=object)
        else:
            frame[f"direccion_{model_name}"] = classify_direction(
                frame[f"cambio_{model_name}"], tau
            )
    return frame


def _bootstrap_indices(row_count: int, block_length: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    blocks_per_sample = int(np.ceil(row_count / block_length))
    offsets = np.arange(block_length)
    samples = np.empty((BOOTSTRAP_REPLICATES, row_count), dtype=np.int64)
    for replicate in range(BOOTSTRAP_REPLICATES):
        starts = rng.integers(
            0,
            row_count - block_length + 1,
            size=blocks_per_sample,
        )
        sample = np.concatenate([start + offsets for start in starts])[:row_count]
        samples[replicate] = sample
    return samples


def bootstrap_rho(
    model_absolute_error: np.ndarray,
    baseline_absolute_error: np.ndarray,
) -> dict[str, Any]:
    indices = _bootstrap_indices(
        len(model_absolute_error),
        BLOCK_LENGTH_DAYS,
    )
    model_mae = model_absolute_error[indices].mean(axis=1)
    baseline_mae = baseline_absolute_error[indices].mean(axis=1)
    rho_samples = model_mae / baseline_mae
    return {
        "estimate": float(
            model_absolute_error.mean() / baseline_absolute_error.mean()
        ),
        "ci_95_percentile": [
            float(np.quantile(rho_samples, 0.025)),
            float(np.quantile(rho_samples, 0.975)),
        ],
        "bloque_dias": BLOCK_LENGTH_DAYS,
        "remuestreos": BOOTSTRAP_REPLICATES,
        "semilla": BOOTSTRAP_SEED,
    }


def calculate_transition_metrics(
    frame: pd.DataFrame,
    tau: float,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for transition in TRANSITIONS:
        subset = frame.loc[frame["transicion"].eq(transition)].copy()
        n_days = int(len(subset))
        item: dict[str, Any] = {
            "n": n_days,
            "fraccion_dias": float(n_days / len(frame)),
            "poco_fiable": n_days < 50,
            "MAE": {},
            "rho_vs_B1": {},
        }
        baseline_error = np.abs(
            subset["persistencia"].to_numpy(dtype=float)
            - subset["y_real"].to_numpy(dtype=float)
        )
        for model_name, prediction_column in MODEL_COLUMNS.items():
            model_error = np.abs(
                subset[prediction_column].to_numpy(dtype=float)
                - subset["y_real"].to_numpy(dtype=float)
            )
            item["MAE"][model_name] = float(model_error.mean())

        for model_name in ("HGB-S1", "RF-S1"):
            model_error = np.abs(
                subset[MODEL_COLUMNS[model_name]].to_numpy(dtype=float)
                - subset["y_real"].to_numpy(dtype=float)
            )
            if n_days >= BLOCK_LENGTH_DAYS and baseline_error.mean() > 0:
                item["rho_vs_B1"][model_name] = bootstrap_rho(
                    model_error,
                    baseline_error,
                )
            else:
                item["rho_vs_B1"][model_name] = {
                    "estimate": None,
                    "ci_95_percentile": None,
                    "motivo": "grupo insuficiente",
                }

        meaningful = subset.loc[subset["cambio_real"].abs() > tau]
        for model_name in ("HGB-S1", "RF-S1"):
            if len(meaningful):
                ratios = (
                    meaningful[f"cambio_{model_name}"].abs()
                    / meaningful["cambio_real"].abs()
                )
                item[f"mediana_abs_cambio_predicho_real_{model_name}"] = float(
                    ratios.median()
                )
                item[f"fraccion_signo_correcto_{model_name}"] = float(
                    np.mean(
                        np.sign(meaningful[f"cambio_{model_name}"])
                        == np.sign(meaningful["cambio_real"])
                    )
                )
            else:
                item[f"mediana_abs_cambio_predicho_real_{model_name}"] = None
                item[f"fraccion_signo_correcto_{model_name}"] = None
        results[transition] = item
    return results


def calculate_extreme_change_metrics(
    frame: pd.DataFrame,
    train: pd.DataFrame,
) -> dict[str, Any]:
    train_abs_changes = (
        pd.to_numeric(train["y_next"], errors="raise")
        - pd.to_numeric(train["price_t"], errors="raise")
    ).abs()
    threshold = float(train_abs_changes.quantile(0.95))
    subset = frame.loc[frame["cambio_real"].abs() >= threshold].copy()
    results: dict[str, Any] = {
        "n": int(len(subset)),
        "fraccion_dias": float(len(subset) / len(frame)),
        "umbral_percentil_95_train_cop_kwh": threshold,
        "modelos": {},
    }
    for model_name in ("HGB-S1", "RF-S1"):
        fractions = subset[f"cambio_{model_name}"] / subset["cambio_real"]
        results["modelos"][model_name] = {
            "mediana_fraccion_cambio_real_capturada": float(
                fractions.median()
            ),
            "fraccion_signo_correcto": float(
                np.mean(
                    np.sign(subset[f"cambio_{model_name}"])
                    == np.sign(subset["cambio_real"])
                )
            ),
        }
    return results


def calculate_direction_confusion(
    frame: pd.DataFrame,
    tau: float,
) -> dict[str, Any]:
    real_direction = classify_direction(frame["cambio_real"], tau)
    results: dict[str, Any] = {}
    for model_name in ("B1", "HGB-S1", "RF-S1"):
        predicted_direction = frame[f"direccion_{model_name}"].to_numpy(dtype=str)
        matrix = confusion_matrix(
            real_direction,
            predicted_direction,
            labels=list(DIRECTION_NAMES),
        )
        normalized = confusion_matrix(
            real_direction,
            predicted_direction,
            labels=list(DIRECTION_NAMES),
            normalize="true",
        )
        precision = precision_score(
            real_direction,
            predicted_direction,
            labels=list(DIRECTION_NAMES),
            average=None,
            zero_division=0,
        )
        recall = recall_score(
            real_direction,
            predicted_direction,
            labels=list(DIRECTION_NAMES),
            average=None,
            zero_division=0,
        )
        f1 = f1_score(
            real_direction,
            predicted_direction,
            labels=list(DIRECTION_NAMES),
            average=None,
            zero_division=0,
        )
        results[model_name] = {
            "clases": list(DIRECTION_NAMES),
            "matriz_conteos": matrix.astype(int).tolist(),
            "matriz_normalizada_filas": normalized.tolist(),
            "exactitud": float(
                accuracy_score(real_direction, predicted_direction)
            ),
            "exactitud_balanceada": float(
                balanced_accuracy_score(real_direction, predicted_direction)
            ),
            "precision_por_clase": {
                name: float(value)
                for name, value in zip(DIRECTION_NAMES, precision)
            },
            "exhaustividad_por_clase": {
                name: float(value)
                for name, value in zip(DIRECTION_NAMES, recall)
            },
            "f1_por_clase": {
                name: float(value)
                for name, value in zip(DIRECTION_NAMES, f1)
            },
            "f1_macro": float(
                f1_score(
                    real_direction,
                    predicted_direction,
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    return results


def save_confusion_figure(output_path: Path, confusion: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    image = None
    for ax, model_name in zip(axes, ("B1", "HGB-S1", "RF-S1")):
        matrix = np.asarray(confusion[model_name]["matriz_normalizada_filas"])
        counts = np.asarray(confusion[model_name]["matriz_conteos"])
        image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(3), DIRECTION_NAMES)
        ax.set_yticks(range(3), DIRECTION_NAMES)
        ax.set_xlabel("Dirección predicha")
        ax.set_ylabel("Dirección real")
        for row in range(3):
            for column in range(3):
                ax.text(
                    column,
                    row,
                    f"{matrix[row, column]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > 0.5 else "black",
                )
                ax.text(
                    column,
                    row + 0.28,
                    f"n={counts[row, column]}",
                    ha="center",
                    va="center",
                    fontsize=7,
                )
    fig.colorbar(image, ax=axes.tolist(), shrink=0.75)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_rho_figure(
    output_path: Path,
    transition_metrics: dict[str, Any],
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x_positions = np.arange(len(TRANSITIONS))
    width = 0.36
    for offset, model_name, color in (
        (-width / 2, "HGB-S1", "#1f77b4"),
        (width / 2, "RF-S1", "#ff7f0e"),
    ):
        estimates = []
        lower = []
        upper = []
        for transition in TRANSITIONS:
            result = transition_metrics[transition]["rho_vs_B1"][model_name]
            estimate = result["estimate"]
            estimates.append(estimate if estimate is not None else np.nan)
            if result["ci_95_percentile"] is None:
                lower.append(np.nan)
                upper.append(np.nan)
            else:
                lower.append(result["ci_95_percentile"][0])
                upper.append(result["ci_95_percentile"][1])
        estimates_array = np.asarray(estimates, dtype=float)
        lower_array = np.asarray(lower, dtype=float)
        upper_array = np.asarray(upper, dtype=float)
        yerr = np.vstack(
            (
                estimates_array - lower_array,
                upper_array - estimates_array,
            )
        )
        ax.bar(
            x_positions + offset,
            estimates_array,
            width,
            yerr=yerr,
            capsize=4,
            color=color,
            label=model_name,
        )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x_positions, TRANSITIONS)
    ax.set_ylabel("ρ = MAE del modelo / MAE de B1")
    ax.set_xlabel("Tipo de transición")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _number(value: float, decimals: int = 4) -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value:.{decimals}f}".replace(".", ",")


def write_markdown(
    output_path: Path,
    tau: float,
    transition_metrics: dict[str, Any],
    extreme_metrics: dict[str, Any],
    confusion: dict[str, Any],
) -> None:
    lines = [
        "# Análisis exploratorio post hoc",
        "",
        f"Umbral de dirección τ (mediana de |cambio diario| en TRAIN): "
        f"{tau:.6f} COP/kWh.",
        "",
        "## Transiciones",
        "",
        "| Transición | n | Fracción | Fiabilidad | MAE B1 | MAE HGB-S1 | MAE RF-S1 | "
        "ρ HGB-S1 (IC 95 %) | ρ RF-S1 (IC 95 %) | Mediana |predicho|/|real| HGB-S1 | "
        "Signo correcto HGB-S1 | Mediana |predicho|/|real| RF-S1 | Signo correcto RF-S1 |",
        "|---|---:|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for transition in TRANSITIONS:
        item = transition_metrics[transition]
        hgb_rho = item["rho_vs_B1"]["HGB-S1"]
        rf_rho = item["rho_vs_B1"]["RF-S1"]

        def rho_text(result: dict[str, Any]) -> str:
            if result["estimate"] is None:
                return "—"
            low, high = result["ci_95_percentile"]
            return f"{_number(result['estimate'])} [{_number(low)}, {_number(high)}]"

        def optional(value: float | None) -> str:
            return "—" if value is None else _number(value)

        lines.append(
            "| "
            + " | ".join(
                [
                    transition,
                    str(item["n"]),
                    f"{item['fraccion_dias']:.2%}".replace(".", ","),
                    "Poco fiable" if item["poco_fiable"] else "Adecuada",
                    _number(item["MAE"]["B1"]),
                    _number(item["MAE"]["HGB-S1"]),
                    _number(item["MAE"]["RF-S1"]),
                    rho_text(hgb_rho),
                    rho_text(rf_rho),
                    optional(item["mediana_abs_cambio_predicho_real_HGB-S1"]),
                    optional(item["fraccion_signo_correcto_HGB-S1"]),
                    optional(item["mediana_abs_cambio_predicho_real_RF-S1"]),
                    optional(item["fraccion_signo_correcto_RF-S1"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Cambios extremos",
            "",
            "Umbral: percentil 95 de |cambio| en train = "
            f"{extreme_metrics['umbral_percentil_95_train_cop_kwh']:.6f} COP/kWh.",
            f"Días incluidos: {extreme_metrics['n']} "
            f"({extreme_metrics['fraccion_dias']:.2%}).",
            "",
            "| Modelo | Mediana de cambio predicho/cambio real | "
            "Fracción con signo correcto |",
            "|---|---:|---:|",
        ]
    )
    for model_name in ("HGB-S1", "RF-S1"):
        item = extreme_metrics["modelos"][model_name]
        lines.append(
            f"| {model_name} | "
            f"{_number(item['mediana_fraccion_cambio_real_capturada'])} | "
            f"{_number(item['fraccion_signo_correcto'])} |"
        )

    lines.extend(
        [
            "",
            "## Dirección: matrices de confusión",
            "",
            "La matriz muestra reales en filas y predicciones en columnas.",
            "",
        ]
    )
    for model_name in ("B1", "HGB-S1", "RF-S1"):
        item = confusion[model_name]
        lines.extend(
            [
                f"### {model_name}",
                "",
                "| Clase real | Baja | Estable | Sube |",
                "|---|---:|---:|---:|",
            ]
        )
        for index, name in enumerate(DIRECTION_NAMES):
            counts = item["matriz_conteos"][index]
            lines.append(
                f"| {name.capitalize()} | {counts[0]} | "
                f"{counts[1]} | {counts[2]} |"
            )
        lines.extend(
            [
                "",
                "| Métrica | Valor |",
                "|---|---:|",
                f"| Exactitud | {_number(item['exactitud'])} |",
                f"| Exactitud balanceada | "
                f"{_number(item['exactitud_balanceada'])} |",
                f"| F1 macro | {_number(item['f1_macro'])} |",
                "",
                "| Clase | Precisión | Exhaustividad | F1 |",
                "|---|---:|---:|---:|",
            ]
        )
        for name in DIRECTION_NAMES:
            lines.append(
                f"| {name.capitalize()} | "
                f"{_number(item['precision_por_clase'][name])} | "
                f"{_number(item['exhaustividad_por_clase'][name])} | "
                f"{_number(item['f1_por_clase'][name])} |"
            )
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_exploratory_post_test(project_root: Path) -> dict[str, Path]:
    train = pd.read_csv(
        project_root / "data" / "processed" / "train.csv",
        usecols=["target_date", "y_next", "price_t"],
    )
    test = pd.read_csv(
        project_root / "data" / "processed" / "test.csv",
        usecols=[
            "target_date",
            "y_next",
            "price_t",
            "target_is_non_working",
        ],
        parse_dates=["target_date"],
    )
    predictions = _read_saved_predictions(project_root)

    tau = calculate_tau(train)
    print(f"tau = {tau:.6f} COP/kWh")

    frame = add_transition_and_changes(predictions, test, tau)
    transition_metrics = calculate_transition_metrics(frame, tau)
    extreme_metrics = calculate_extreme_change_metrics(frame, train)
    confusion = calculate_direction_confusion(frame, tau)

    output_date = date.today().isoformat()
    experiments = project_root / "experiments"
    figures = project_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    json_path = experiments / f"exploratory_post_test_{output_date}.json"
    markdown_path = experiments / f"exploratory_post_test_{output_date}.md"
    confusion_path = figures / "fig_confusion_direccion.png"
    rho_path = figures / "fig_rho_transicion.png"
    for path in (json_path, markdown_path, confusion_path, rho_path):
        _require_new(path)

    result = {
        "fecha_analisis": output_date,
        "naturaleza": (
            "Exploratorio post hoc; no modifica selección, modelo, "
            "criterio de éxito ni umbral."
        ),
        "tau_cop_kwh": tau,
        "tau_definicion": "mediana de |y_next - price_t| en TRAIN",
        "n_prueba": int(len(frame)),
        "transiciones": transition_metrics,
        "cambios_extremos": extreme_metrics,
        "matrices_direccion": confusion,
    }
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(
        markdown_path,
        tau,
        transition_metrics,
        extreme_metrics,
        confusion,
    )
    save_confusion_figure(confusion_path, confusion)
    save_rho_figure(rho_path, transition_metrics)

    return {
        "json": json_path,
        "markdown": markdown_path,
        "confusion_figure": confusion_path,
        "rho_figure": rho_path,
    }


if __name__ == "__main__":
    run_exploratory_post_test(Path(__file__).resolve().parents[2])
