"""Analiza incertidumbre y casos a partir de predicciones ya guardadas."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
BLOCK_LENGTHS = (14, 7, 30)
RAW_CONTEXT_COLUMNS = (
    "date",
    "PPPrecBolsNaci",
    "AporEner",
    "AporEnerMediHist",
    "VoluUtilDiarEner",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ensure_new_output(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"No se sobrescribe un artefacto existente: {path}")


def _bootstrap_indices(
    row_count: int,
    block_length: int,
    replicates: int,
    seed: int,
) -> np.ndarray:
    if row_count < block_length:
        raise ValueError("El bloque debe caber dentro de la serie de errores.")
    rng = np.random.default_rng(seed)
    blocks_per_sample = int(np.ceil(row_count / block_length))
    offsets = np.arange(block_length)
    samples = np.empty((replicates, row_count), dtype=np.int64)
    for replicate in range(replicates):
        starts = rng.integers(
            0, row_count - block_length + 1, size=blocks_per_sample
        )
        sample = np.concatenate([start + offsets for start in starts])[:row_count]
        samples[replicate] = sample
    return samples


def _bootstrap_model(
    model_absolute_error: np.ndarray,
    baseline_absolute_error: np.ndarray,
    block_length: int,
) -> dict[str, Any]:
    indices = _bootstrap_indices(
        len(model_absolute_error),
        block_length,
        BOOTSTRAP_REPLICATES,
        BOOTSTRAP_SEED,
    )
    model_mae = model_absolute_error[indices].mean(axis=1)
    baseline_mae = baseline_absolute_error[indices].mean(axis=1)
    rho = model_mae / baseline_mae
    difference = model_mae - baseline_mae
    return {
        "block_length_days": block_length,
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "rho_vs_B1": {
            "estimate": float(model_absolute_error.mean() / baseline_absolute_error.mean()),
            "ci_95_percentile": [
                float(np.quantile(rho, 0.025)),
                float(np.quantile(rho, 0.975)),
            ],
        },
        "mae_difference_vs_B1_cop_kwh": {
            "estimate": float(
                model_absolute_error.mean() - baseline_absolute_error.mean()
            ),
            "ci_95_percentile": [
                float(np.quantile(difference, 0.025)),
                float(np.quantile(difference, 0.975)),
            ],
        },
    }


def _read_context(daily_wide_path: Path, predictions: pd.DataFrame) -> pd.DataFrame:
    """Obtiene solo variables conocidas de t, nunca la etiqueta del objetivo."""
    required = set(RAW_CONTEXT_COLUMNS)
    max_input_date = (
        pd.to_datetime(predictions["target_date"]).max() - pd.Timedelta(days=1)
    )
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        daily_wide_path,
        usecols=list(RAW_CONTEXT_COLUMNS),
        chunksize=512,
    ):
        chunk["date"] = pd.to_datetime(chunk["date"], errors="raise")
        eligible = chunk.loc[chunk["date"] <= max_input_date].copy()
        if not eligible.empty:
            chunks.append(eligible)
        if chunk["date"].max() > max_input_date:
            break
    if not chunks:
        raise ValueError("daily_wide.csv no contiene el historial requerido.")
    source = pd.concat(chunks, ignore_index=True)
    if set(source.columns) != required:
        raise ValueError("daily_wide.csv no contiene exactamente las columnas fuente.")
    source = source.sort_values("date", kind="stable").reset_index(drop=True)
    if source["date"].duplicated().any():
        raise ValueError("daily_wide.csv contiene fechas duplicadas.")
    if not source["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("daily_wide.csv tiene huecos en la serie diaria.")
    for column in RAW_CONTEXT_COLUMNS[1:]:
        source[column] = pd.to_numeric(source[column], errors="raise")
    if (source["AporEnerMediHist"] == 0).any():
        raise ValueError("AporEnerMediHist contiene cero; no se puede formar la razón.")
    source["aportes_ratio_t"] = (
        source["AporEner"] / source["AporEnerMediHist"]
    )
    source["cambio_precio_7d"] = source["PPPrecBolsNaci"].diff(7)
    source = source.rename(
        columns={
            "date": "fecha_t",
            "PPPrecBolsNaci": "PPPrecBolsNaci(t)",
            "VoluUtilDiarEner": "volumen_util_t",
        }
    )

    case_dates = pd.to_datetime(predictions["target_date"]) - pd.Timedelta(days=1)
    requested = pd.DataFrame({"fecha_t": case_dates})
    context = requested.merge(source, on="fecha_t", how="left", validate="one_to_one")
    if context[["PPPrecBolsNaci(t)", "cambio_precio_7d", "aportes_ratio_t", "volumen_util_t"]].isna().any().any():
        missing = context.loc[
            context[
                [
                    "PPPrecBolsNaci(t)",
                    "cambio_precio_7d",
                    "aportes_ratio_t",
                    "volumen_util_t",
                ]
            ].isna().any(axis=1),
            "fecha_t",
        ]
        raise ValueError(
            "Faltan datos fuente para fechas t: "
            f"{missing.dt.strftime('%Y-%m-%d').tolist()[:5]}"
        )
    return context


def _select_cases(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy().reset_index(drop=True)
    frame["abs_error_HGB-S1"] = np.abs(
        frame["pred_HGB-S1"] - frame["y_real"]
    )
    frame["abs_error_RF-S1"] = np.abs(
        frame["pred_RF-S1"] - frame["y_real"]
    )
    frame["abs_error_B1"] = np.abs(frame["persistencia"] - frame["y_real"])
    frame["deterioration_HGB_vs_B1"] = (
        frame["abs_error_HGB-S1"] - frame["abs_error_B1"]
    )
    selected: dict[int, list[str]] = {}

    def add(indices: list[int], label: str) -> None:
        for index in indices:
            selected.setdefault(index, []).append(label)

    ordered_errors = frame.sort_values(
        ["abs_error_HGB-S1", "target_date"],
        ascending=[False, True],
        kind="stable",
    )
    add(ordered_errors.head(10).index.tolist(), "10_mayores_errores_HGB")

    worsened = frame.loc[frame["deterioration_HGB_vs_B1"] > 0].sort_values(
        ["deterioration_HGB_vs_B1", "target_date"],
        ascending=[False, True],
        kind="stable",
    )
    if len(worsened) < 5:
        raise ValueError("Hay menos de cinco días con empeoramiento frente a B1.")
    add(worsened.head(5).index.tolist(), "5_mayores_empeoramientos_vs_B1")

    improved = frame.loc[frame["deterioration_HGB_vs_B1"] < 0]
    if len(improved) < 5:
        raise ValueError("Hay menos de cinco días con mejora frente a B1.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.choice(improved.index.to_numpy(), size=5, replace=False)
    add(sampled.tolist(), "5_mejoras_aleatorias_semilla_42")

    result = frame.loc[list(selected)].copy()
    result.insert(
        0,
        "selection",
        [";".join(selected[index]) for index in result.index],
    )
    result["error_HGB-S1"] = result["pred_HGB-S1"] - result["y_real"]
    result["error_RF-S1"] = result["pred_RF-S1"] - result["y_real"]
    return result


def _group_counts(frame: pd.DataFrame, year_column: str) -> dict[str, dict[str, int]]:
    return {
        "hydro_regime": {
            str(group): int(count)
            for group, count in frame.groupby("hydro_regime", dropna=False).size().items()
        },
        "tipo_dia": {
            str(group): int(count)
            for group, count in frame.groupby("tipo_dia", dropna=False).size().items()
        },
        "year": {
            str(group): int(count)
            for group, count in frame.groupby(year_column, dropna=False).size().items()
        },
    }


def run_post_test(project_root: Path) -> dict[str, Any]:
    experiments = project_root / "experiments"
    final_runs = sorted(experiments.glob("final_test_*.json"))
    if len(final_runs) != 1:
        raise ValueError(f"Se esperaba un único resultado final; hay {len(final_runs)}.")
    final_json_path = final_runs[0]
    run_date = final_json_path.stem.removeprefix("final_test_")
    prediction_path = experiments / "predictions" / f"final_test_{run_date}.csv"
    validation_path = project_root / "data" / "processed" / "val.csv"
    daily_wide_path = project_root / "data" / "interim" / "daily_wide.csv"
    output_json = experiments / f"post_test_{run_date}.json"
    output_csv = experiments / f"error_cases_{run_date}.csv"
    _ensure_new_output(output_json)
    _ensure_new_output(output_csv)

    final_result = json.loads(final_json_path.read_text(encoding="utf-8"))
    predictions = pd.read_csv(prediction_path)
    required_prediction_columns = {
        "target_date",
        "y_real",
        "persistencia",
        "pred_HGB-S1",
        "pred_RF-S1",
        "hydro_regime",
        "tipo_dia",
        "año",
    }
    missing = required_prediction_columns.difference(predictions.columns)
    if missing:
        raise ValueError(f"Faltan columnas de predicción: {sorted(missing)}")
    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"], errors="raise"
    )
    if predictions["target_date"].duplicated().any():
        raise ValueError("Las predicciones finales tienen target_date duplicadas.")
    for column in ("y_real", "persistencia", "pred_HGB-S1", "pred_RF-S1"):
        predictions[column] = pd.to_numeric(predictions[column], errors="raise")

    absolute_b1 = np.abs(predictions["y_real"] - predictions["persistencia"]).to_numpy()
    uncertainty: dict[str, Any] = {}
    for block_length in BLOCK_LENGTHS:
        uncertainty[str(block_length)] = {
            algorithm: _bootstrap_model(
                np.abs(predictions[f"pred_{algorithm}-S1"] - predictions["y_real"]).to_numpy(),
                absolute_b1,
                block_length,
            )
            for algorithm in ("HGB", "RF")
        }

    cases = _select_cases(predictions)
    context = _read_context(daily_wide_path, cases)
    cases.insert(
        1,
        "fecha_t",
        context["fecha_t"].dt.strftime("%Y-%m-%d").to_numpy(),
    )
    for column in (
        "PPPrecBolsNaci(t)",
        "cambio_precio_7d",
        "aportes_ratio_t",
        "volumen_util_t",
    ):
        cases[column] = context[column].to_numpy()
    cases["target_date"] = cases["target_date"].dt.strftime("%Y-%m-%d")
    val_groups = pd.read_csv(
        validation_path,
        usecols=["hydro_regime", "tipo_dia", "year"],
    )
    group_counts = {
        "val": _group_counts(val_groups, "year"),
        "test": _group_counts(predictions, "año"),
    }
    result = {
        "date": run_date,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {
            "final_result": str(final_json_path.relative_to(project_root)),
            "predictions": str(prediction_path.relative_to(project_root)),
            "context": "data/interim/daily_wide.csv (solo observaciones hasta t)",
            "validation_groups": "data/processed/val.csv (solo columnas de grupos)",
        },
        "bootstrap": {
            "method": "moving block bootstrap; percentile interval",
            "primary_block_days": 14,
            "sensitivity_block_days": [7, 30],
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "models": uncertainty,
        },
        "case_selection": {
            "top_absolute_HGB": 10,
            "top_deterioration_vs_B1": 5,
            "random_improvements": 5,
            "random_seed": BOOTSTRAP_SEED,
            "sampling": "sin reemplazo dentro de la muestra aleatoria; las categorías se conservan si coinciden",
            "unique_days": len(cases),
        },
        "group_counts": group_counts,
        "case_file": str(output_csv.relative_to(project_root)),
        "original_test_sha256": final_result["data"]["evaluation"]["sha256"],
        "context_variables": {
            "PPPrecBolsNaci(t)": "data/interim/daily_wide.csv: PPPrecBolsNaci, fecha t = target_date - 1 día",
            "cambio_precio_7d": (
                "derivado como PPPrecBolsNaci(t) - PPPrecBolsNaci(t-7), "
                "a partir de la serie diaria fuente"
            ),
            "aportes_ratio_t": "AporEner / AporEnerMediHist en fecha t",
            "volumen_util_t": "VoluUtilDiarEner en fecha t",
        },
    }
    cases.to_csv(output_csv, index=False)
    output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def _print_result(result: dict[str, Any]) -> None:
    print("Conteos por subgrupo (n):")
    for partition, groups in result["group_counts"].items():
        print(f"{partition}:")
        for group, counts in groups.items():
            print(f"  {group}: {counts}")
    print(f"Casos de error únicos: {result['case_selection']['unique_days']}")
    print(
        f"Guardado: experiments/post_test_{result['date']}.json y "
        f"experiments/error_cases_{result['date']}.csv"
    )


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    _print_result(run_post_test(root))


if __name__ == "__main__":
    main()
