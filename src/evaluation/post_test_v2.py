"""Regenera casos y evidencia desde artefactos guardados, sin ajustar modelos."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.post_test import _select_cases


PREDICTION_COLUMNS = (
    "target_date",
    "y_real",
    "persistencia",
    "pred_HGB-S1",
    "pred_RF-S1",
    "hydro_regime",
    "tipo_dia",
    "año",
)
TEST_COLUMNS = (
    "target_date",
    "y_next",
    "price_t",
    "aportes_t",
    "aportes_media_hist_t",
    "aportes_ratio_t",
    "volumen_util_t",
)


def _require_new(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"No se sobrescribe un artefacto existente: {path}")


def _number(value: Any, decimals: int = 3) -> str:
    if pd.isna(value):
        return "No disponible en los datos."
    return f"{float(value):,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _read_saved_predictions(experiments: Path) -> tuple[Path, dict[str, Any], pd.DataFrame]:
    final_runs = sorted(experiments.glob("final_test_*.json"))
    if len(final_runs) != 1:
        raise ValueError(f"Se esperaba un único resultado final; hay {len(final_runs)}.")
    final_path = final_runs[0]
    final_result = json.loads(final_path.read_text(encoding="utf-8"))
    prediction_path = experiments.parent / final_result["prediction_file"]
    predictions = pd.read_csv(
        prediction_path,
        usecols=list(PREDICTION_COLUMNS),
        parse_dates=["target_date"],
    )
    if predictions["target_date"].duplicated().any():
        raise ValueError("Las predicciones finales tienen target_date duplicadas.")
    return prediction_path, final_result, predictions


def _case_evidence(
    cases: pd.DataFrame,
    test: pd.DataFrame,
    train: pd.DataFrame,
    daily: pd.DataFrame,
) -> str:
    test_by_date = test.set_index("target_date")
    daily_by_date = daily.set_index("date")["PPPrecBolsNaci"]
    training_changes = np.abs(
        train["y_next"].to_numpy(dtype=float)
        - train["price_t"].to_numpy(dtype=float)
    )
    train_min = float(train["y_next"].min())
    train_max = float(train["y_next"].max())
    lines = [
        "# Evidencia de casos de error",
        "",
        "Fuente: predicciones finales guardadas, `test.csv` (solo lectura), "
        "`train.csv` y la serie diaria de `daily_wide.csv`. "
        "No se entrenaron modelos ni se recalcularon resultados globales.",
        "",
        "El percentil de |cambio real| es la fracción empírica de cambios "
        "absolutos de train menores o iguales al caso. ρ por caso = "
        "|error del modelo| / |error de persistencia|; si el denominador es "
        "cero, se indica como no definido. Los errores se expresan como "
        "predicción − valor real.",
        "",
        f"Rango de `y_next` en train: [{_number(train_min)}, {_number(train_max)}] COP/kWh.",
        "",
    ]

    for number, (_, case) in enumerate(cases.iterrows(), start=1):
        target_date = pd.Timestamp(case["target_date"])
        input_date = target_date - pd.Timedelta(days=1)
        selected_test = test_by_date.loc[target_date]
        y_real = float(case["y_real"])
        if y_real != float(selected_test["y_next"]):
            raise ValueError(
                f"y_real no coincide con test.csv para {target_date:%Y-%m-%d}."
            )

        price_today = float(selected_test["price_t"])
        actual_change = y_real - price_today
        hgb_prediction = float(case["pred_HGB-S1"])
        rf_prediction = float(case["pred_RF-S1"])
        hgb_error = hgb_prediction - y_real
        rf_error = rf_prediction - y_real
        baseline_error = abs(float(case["persistencia"]) - y_real)
        hgb_rho = abs(hgb_error) / baseline_error if baseline_error else np.nan
        rf_rho = abs(rf_error) / baseline_error if baseline_error else np.nan

        abs_actual_change = abs(actual_change)
        percentile = 100.0 * float(np.mean(training_changes <= abs_actual_change))
        repeat_dates = []
        for offset in (-3, -2, -1, 1, 2, 3):
            neighbor_date = target_date + pd.Timedelta(days=offset)
            if neighbor_date in daily_by_date.index:
                if float(daily_by_date.loc[neighbor_date]) == y_real:
                    repeat_dates.append(neighbor_date.strftime("%Y-%m-%d"))

        sequence = []
        for offset in range(-7, 1):
            sequence_date = target_date + pd.Timedelta(days=offset)
            if sequence_date not in daily_by_date.index:
                sequence.append(f"{sequence_date:%Y-%m-%d}: no disponible")
            else:
                sequence.append(
                    f"{sequence_date:%Y-%m-%d}: "
                    f"{_number(daily_by_date.loc[sequence_date])} COP/kWh"
                )

        hydro_mean = float(selected_test["aportes_media_hist_t"])
        hydro_value = float(selected_test["aportes_t"])
        hydro_ratio = float(selected_test["aportes_ratio_t"])
        volume = float(selected_test["volumen_util_t"])
        outside_range = y_real < train_min or y_real > train_max

        def change_summary(prediction: float) -> str:
            predicted_change = prediction - price_today
            same_sign = np.sign(predicted_change) == np.sign(actual_change)
            return (
                f"predicho {_number(predicted_change)} vs. real "
                f"{_number(actual_change)} COP/kWh; "
                f"signo coincide: {'sí' if same_sign else 'no'}"
            )

        lines.extend(
            [
                f"## Caso {number}: {target_date:%Y-%m-%d}",
                "",
                "| Campo | Valor |",
                "|---|---|",
                f"| Fecha t | {input_date:%Y-%m-%d} |",
                f"| Fecha objetivo | {target_date:%Y-%m-%d} |",
                f"| Selección | `{case['selection']}` |",
                f"| Régimen hidrológico | {case['hydro_regime']} |",
                f"| Tipo de día | {case['tipo_dia']} |",
                f"| y_real | {_number(y_real)} COP/kWh |",
                f"| Persistencia | {_number(case['persistencia'])} COP/kWh |",
                f"| Predicción HGB-S1 | {_number(hgb_prediction)} COP/kWh |",
                f"| Predicción RF-S1 | {_number(rf_prediction)} COP/kWh |",
                f"| Error HGB-S1 (predicción − real) | {_number(hgb_error)} COP/kWh |",
                f"| Error RF-S1 (predicción − real) | {_number(rf_error)} COP/kWh |",
                f"| ρ HGB-S1 / persistencia del caso | {_number(hgb_rho, 4) if np.isfinite(hgb_rho) else 'No definido: error de persistencia cero'} |",
                f"| ρ RF-S1 / persistencia del caso | {_number(rf_rho, 4) if np.isfinite(rf_rho) else 'No definido: error de persistencia cero'} |",
                f"| Precio de hoy (`price_t`) | {_number(price_today)} COP/kWh |",
                f"| Cambio del precio en 7 días (t − t−7) | {_number(price_today - float(daily_by_date.loc[input_date - pd.Timedelta(days=7)])) if input_date - pd.Timedelta(days=7) in daily_by_date.index else 'No disponible en la serie'} COP/kWh |",
                f"| Aportes / media histórica | {_number(hydro_value)} / {_number(hydro_mean)}; razón guardada = {_number(hydro_ratio, 4)} |",
                f"| Volumen útil | {_number(volume)} |",
                f"| Percentil de |cambio real| en train | {_number(percentile, 1)} |",
                f"| y_real fuera del rango de train | {'sí' if outside_range else 'no'} |",
                f"| y_real idéntico a un precio en ±3 días | {'sí: ' + ', '.join(repeat_dates) if repeat_dates else 'no'} |",
                f"| Cambio predicho HGB-S1 vs. real | {change_summary(hgb_prediction)} |",
                f"| Cambio predicho RF-S1 vs. real | {change_summary(rf_prediction)} |",
                "",
                "**Secuencia de precios desde t−6 hasta t+1:**",
                "",
                *[f"- {value}" for value in sequence],
                "",
            ]
        )
    return "\n".join(lines)


def run_post_test_v2(project_root: Path) -> tuple[Path, Path]:
    """Escribe CSV corregido y evidencia; el test se abre solo para lectura."""
    experiments = project_root / "experiments"
    output_date = date.today().isoformat()
    cases_path = experiments / f"error_cases_{output_date}_v2.csv"
    evidence_path = experiments / f"error_evidence_{output_date}.md"
    _require_new(cases_path)
    _require_new(evidence_path)

    prediction_path, _, predictions = _read_saved_predictions(experiments)
    cases = _select_cases(predictions)
    cases["target_date"] = pd.to_datetime(cases["target_date"], errors="raise")
    cases["fecha_t"] = cases["target_date"] - pd.Timedelta(days=1)

    test_path = project_root / "data" / "processed" / "test.csv"
    test = pd.read_csv(
        test_path,
        usecols=list(TEST_COLUMNS),
        parse_dates=["target_date"],
    )
    if test["target_date"].duplicated().any():
        raise ValueError("test.csv contiene target_date duplicadas.")
    aligned = cases[["target_date", "y_real"]].merge(
        test[["target_date", "y_next"]],
        on="target_date",
        how="left",
        validate="one_to_one",
    )
    if aligned["y_next"].isna().any() or not np.array_equal(
        aligned["y_real"].to_numpy(dtype=float),
        aligned["y_next"].to_numpy(dtype=float),
    ):
        raise ValueError("y_real no coincide con y_next de test.csv en todos los casos.")
    if not (
        cases["fecha_t"] + pd.Timedelta(days=1) == cases["target_date"]
    ).all():
        raise ValueError("La fecha t no precede en un día a target_date.")

    selected_test = cases[["target_date"]].merge(
        test,
        on="target_date",
        how="left",
        validate="one_to_one",
    )
    cases["PPPrecBolsNaci(t)"] = selected_test["price_t"].to_numpy()
    cases["cambio_precio_7d"] = np.nan
    cases["aportes_ratio_t"] = selected_test["aportes_ratio_t"].to_numpy()
    cases["volumen_util_t"] = selected_test["volumen_util_t"].to_numpy()

    train_path = project_root / "data" / "processed" / "train.csv"
    train = pd.read_csv(
        train_path,
        usecols=["target_date", "y_next", "price_t"],
        parse_dates=["target_date"],
    )
    daily_path = project_root / "data" / "interim" / "daily_wide.csv"
    daily = pd.read_csv(
        daily_path,
        usecols=[
            "date",
            "PPPrecBolsNaci",
            "AporEner",
            "AporEnerMediHist",
            "VoluUtilDiarEner",
        ],
        parse_dates=["date"],
    )
    if daily["date"].duplicated().any():
        raise ValueError("daily_wide.csv contiene fechas duplicadas.")
    price_by_date = daily.set_index("date")["PPPrecBolsNaci"]
    for index, case in cases.iterrows():
        t_date = case["fecha_t"]
        previous_week = t_date - pd.Timedelta(days=7)
        if t_date in price_by_date.index and previous_week in price_by_date.index:
            cases.loc[index, "cambio_precio_7d"] = (
                price_by_date.loc[t_date] - price_by_date.loc[previous_week]
            )

    cases["target_date"] = cases["target_date"].dt.strftime("%Y-%m-%d")
    cases["fecha_t"] = cases["fecha_t"].dt.strftime("%Y-%m-%d")
    evidence = _case_evidence(cases.assign(
        target_date=pd.to_datetime(cases["target_date"])
    ), test, train, daily)
    cases.to_csv(cases_path, index=False)
    evidence_path.write_text(evidence, encoding="utf-8")

    print(f"Casos corregidos: {cases_path.relative_to(project_root)}")
    print(f"Evidencia por caso: {evidence_path.relative_to(project_root)}")
    print(f"Predicciones fuente: {prediction_path.relative_to(project_root)}")
    return cases_path, evidence_path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    run_post_test_v2(root)


if __name__ == "__main__":
    main()
