"""Interfaz Streamlit local para el pronóstico HGB-S1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import streamlit as st

from src.app_logic import AppLogic


ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ("train", "val", "test")
TARGET_COLUMN = "y_next"


@st.cache_resource
def load_logic() -> AppLogic:
    """Carga una vez el artefacto local ya entrenado."""
    return AppLogic.load(ROOT)


@st.cache_data
def load_dashboard_data(feature_columns: tuple[str, ...]) -> pd.DataFrame:
    """Carga las columnas de presentación, sin incluirlas en la ruta de inferencia."""
    frames: list[pd.DataFrame] = []
    for partition in PARTITIONS:
        path = ROOT / "data" / "processed" / f"{partition}.csv"
        columns = ["date", "target_date", TARGET_COLUMN, *feature_columns]
        frame = pd.read_csv(path, usecols=columns)
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        frame["target_date"] = pd.to_datetime(frame["target_date"], errors="raise")
        frame["partition"] = partition
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)


def _show_range_warning(
    logic: AppLogic, row: pd.Series | dict[str, Any]
) -> None:
    """Muestra el rango de entrenamiento si el escenario extrapola."""
    outside = logic.out_of_range(row)
    if outside:
        details = "; ".join(
            f"{name}: {values['value']:g} (rango {values['min']:g}–{values['max']:g})"
            for name, values in outside.items()
        )
        st.warning(f"Valores fuera del rango de train+val: {details}")


def _scenario_editor(
    logic: AppLogic, selected_features: pd.Series, selected_date: pd.Timestamp
) -> None:
    """Permite editar las variables y calcular un escenario hipotético."""
    st.caption(
        "Escenario hipotético: modifica las 23 variables disponibles al cierre de t. "
        "El valor real no se usa en esta pestaña."
    )
    initial = pd.DataFrame(
        {
            "variable": logic.feature_columns,
            "valor": [str(selected_features[name]) for name in logic.feature_columns],
        }
    )
    edited = st.data_editor(
        initial,
        hide_index=True,
        num_rows="fixed",
        key=f"scenario-{selected_date.date().isoformat()}",
        column_config={
            "variable": st.column_config.TextColumn("Variable", disabled=True),
            "valor": st.column_config.TextColumn("Valor editable"),
        },
        width="stretch",
    )
    scenario = dict(zip(edited["variable"], edited["valor"], strict=True))
    try:
        prediction = logic.predict_next(scenario)
        persistence = logic.persistence(scenario)
        _show_range_warning(logic, scenario)
    except (TypeError, ValueError) as error:
        st.error(f"Revisa las entradas: {error}")
        return

    left, right = st.columns(2)
    left.metric("Persistencia del escenario", f"{persistence:,.2f} COP/kWh")
    right.metric("Pronóstico HGB-S1", f"{prediction:,.2f} COP/kWh")


def main() -> None:
    """Presenta pronóstico, línea base, valor real informativo y escenario."""
    st.set_page_config(page_title="Pronóstico precio de bolsa", layout="wide")
    st.title("Pronóstico diario del precio de bolsa")
    st.error(
        "En prueba (678 días) el modelo reduce el MAE 6,2 % frente a la persistencia "
        "(ρ = 0,938; IC 95 % 0,919–0,956). El umbral del 10 % NO se alcanzó. "
        "Pronóstico a 1 día con información hasta t; no es asesoría financiera."
    )

    try:
        logic = load_logic()
        data = load_dashboard_data(tuple(logic.feature_columns))
    except (FileNotFoundError, KeyError, ValueError, OSError) as error:
        st.error(f"No fue posible cargar el prototipo local: {error}")
        st.stop()

    partition_by_date = data.set_index(data["date"].dt.strftime("%Y-%m-%d"))[
        "partition"
    ].to_dict()
    dates = data["date"].dt.strftime("%Y-%m-%d").tolist()
    selected_date_text = st.selectbox(
        "Fecha t (día de origen)",
        options=dates,
        index=len(dates) - 1,
        format_func=lambda value: f"{value} · {partition_by_date[value]}",
    )
    selected_date = pd.Timestamp(selected_date_text)
    selected = data.loc[data["date"] == selected_date].iloc[0]
    target_date = pd.Timestamp(selected["target_date"])

    if selected["partition"] in ("train", "val"):
        st.warning(
            f"Esta fecha pertenece a {selected['partition']}: el modelo ya vio estos "
            "datos durante el entrenamiento o la selección."
        )
    st.caption(
        f"El pronóstico corresponde a t+1: {target_date.date().isoformat()}."
    )

    feature_row = selected.loc[logic.feature_columns]
    try:
        prediction = logic.predict_next(feature_row)
        persistence = logic.persistence(feature_row)
    except (TypeError, ValueError) as error:
        st.error(f"No se pudo calcular el pronóstico: {error}")
        st.stop()

    actual = pd.to_numeric(pd.Series([selected[TARGET_COLUMN]]), errors="coerce").iloc[0]
    if not pd.notna(actual) or not np.isfinite(float(actual)):
        st.error("El valor real informativo no es numérico y finito.")
        st.stop()
    actual_value = float(actual)
    persistence_error = abs(actual_value - persistence)
    model_error = abs(actual_value - prediction)
    improvement = persistence_error - model_error

    metric_columns = st.columns(3)
    metric_columns[0].metric("Persistencia B1", f"{persistence:,.2f} COP/kWh")
    metric_columns[1].metric("Pronóstico HGB-S1", f"{prediction:,.2f} COP/kWh")
    metric_columns[2].metric(
        "Valor real (solo informativo)",
        f"{actual_value:,.2f} COP/kWh",
    )
    st.metric(
        "Reducción del error absoluto frente a B1",
        f"{improvement:+,.2f} COP/kWh",
        help="Positivo: el pronóstico tuvo menor error absoluto que la persistencia.",
    )

    historical = data.loc[data["target_date"] <= selected_date].tail(60)
    chart = historical.set_index("target_date")[[TARGET_COLUMN]].rename(
        columns={TARGET_COLUMN: "Precio real histórico"}
    )
    chart.loc[target_date, "Pronóstico HGB-S1"] = prediction
    st.subheader("Últimos 60 días y pronóstico")
    st.line_chart(chart.sort_index())

    tab_forecast, tab_scenario = st.tabs(["Pronóstico", "Escenario"])
    with tab_forecast:
        st.caption(
            "La predicción usa únicamente las variables de entrada de la fecha t. "
            "El valor real se presenta después del cálculo y solo como referencia."
        )
    with tab_scenario:
        _scenario_editor(logic, feature_row, selected_date)

    card_date = logic.model_card.get("created_at_utc", "no indicada")
    model_version = logic.model_card.get("versions", {}).get(
        "scikit_learn", "no indicada"
    )
    st.divider()
    st.caption(
        "Weather data by Open-Meteo.com (CC BY 4.0) · Fuente: XM · "
        f"Modelo: {logic.model_card.get('model', 'HGB-S1')} "
        f"(scikit-learn {model_version}; exportado {card_date}) · "
        f"Fecha de corte: {logic.config['data_cutoff']}."
    )


if __name__ == "__main__":
    main()
