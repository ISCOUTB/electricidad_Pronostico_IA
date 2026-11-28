"""Prototipo Streamlit del pronóstico diario HGB-S1."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import __main__

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.app_logic import AppLogic
from src.models.export_model import MeanSeedRegressor


if not hasattr(__main__, "MeanSeedRegressor"):
    __main__.MeanSeedRegressor = MeanSeedRegressor


ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ("train", "val", "test")
TARGET_COLUMN = "y_next"
EXAMPLE_DATES = {
    "rebote": "2026-06-15",
    "domingo": "2025-01-04",
    "mejora": "2026-04-07",
}

VARIABLE_DESCRIPTIONS = {
    "price_t": "Precio observado hoy.",
    "price_lag_1": "Precio de ayer.",
    "price_lag_2": "Precio de hace dos días.",
    "price_lag_3": "Precio de hace tres días.",
    "price_lag_6": "Precio de hace seis días.",
    "price_mean_7d": "Promedio móvil del precio en 7 días.",
    "price_mean_14d": "Promedio móvil del precio en 14 días.",
    "price_mean_30d": "Promedio móvil del precio en 30 días.",
    "price_std_7d": "Variabilidad del precio en 7 días.",
    "price_std_30d": "Variabilidad del precio en 30 días.",
    "price_max_30d": "Máximo precio observado en 30 días.",
    "demand_t": "Demanda del SIN al cierre de t.",
    "demand_mean_7d": "Promedio móvil de demanda en 7 días.",
    "target_day_of_week": "Día de la semana de t+1, 0=lunes.",
    "target_is_non_working": "1 si t+1 es fin de semana o festivo.",
    "target_month": "Mes de t+1.",
    "aportes_t": "Aportes hídricos observados en t.",
    "aportes_media_hist_t": "Media histórica de aportes.",
    "aportes_ratio_t": "Aportes respecto de su media histórica.",
    "aportes_ratio_mean_7d": "Razón de aportes promedio en 7 días.",
    "aportes_ratio_mean_30d": "Razón de aportes promedio en 30 días.",
    "volumen_util_t": "Volumen útil de embalses.",
    "volumen_util_change_7d": "Cambio del volumen útil en 7 días.",
}

VARIABLE_GROUPS = {
    "price_t": "Precio",
    "price_lag_1": "Precio",
    "price_lag_2": "Precio",
    "price_lag_3": "Precio",
    "price_lag_6": "Precio",
    "price_mean_7d": "Precio",
    "price_mean_14d": "Precio",
    "price_mean_30d": "Precio",
    "price_std_7d": "Precio",
    "price_std_30d": "Precio",
    "price_max_30d": "Precio",
    "demand_t": "Demanda",
    "demand_mean_7d": "Demanda",
    "target_day_of_week": "Calendario",
    "target_is_non_working": "Calendario",
    "target_month": "Calendario",
    "aportes_t": "Hidrología",
    "aportes_media_hist_t": "Hidrología",
    "aportes_ratio_t": "Hidrología",
    "aportes_ratio_mean_7d": "Hidrología",
    "aportes_ratio_mean_30d": "Hidrología",
    "volumen_util_t": "Hidrología",
    "volumen_util_change_7d": "Hidrología",
}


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
        frame["target_date"] = pd.to_datetime(
            frame["target_date"], errors="raise"
        )
        frame["partition"] = partition
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(
        drop=True
    )


@st.cache_data
def load_error_cases() -> pd.DataFrame:
    """Lee la tabla de los 20 casos guardada por el equipo."""
    paths = sorted(ROOT.glob("experiments/error_cases_*_v2.csv"))
    if len(paths) != 1:
        raise ValueError("Se necesita exactamente una tabla de casos de error.")
    return pd.read_csv(paths[0], parse_dates=["target_date", "fecha_t"])


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    """Lee las predicciones finales guardadas."""
    paths = sorted(
        ROOT.glob("experiments/predictions/final_test_*.csv")
    )
    if len(paths) != 1:
        raise ValueError("Se necesita exactamente un archivo de predicción final.")
    return pd.read_csv(paths[0], parse_dates=["target_date"])


@st.cache_data
def load_config() -> dict[str, Any]:
    """Carga la configuración local del proyecto."""
    return yaml.safe_load((ROOT / "config" / "config.yaml").read_text(
        encoding="utf-8"
    ))


@st.cache_data
def get_train_threshold() -> float:
    """Calcula τ solo con datos de entrenamiento."""
    train = pd.read_csv(
        ROOT / "data" / "processed" / "train.csv",
        usecols=["y_next", "price_t"],
    )
    changes = (
        pd.to_numeric(train["y_next"], errors="raise")
        - pd.to_numeric(train["price_t"], errors="raise")
    ).abs()
    return float(changes.median())


def direction_label(prediction: float, persistence: float) -> str:
    """Describe la lectura simple de subida, baja o estabilidad."""
    difference = prediction - persistence
    tau = load_config().get("prototype", {}).get("direction_tau_cop_kwh")
    if tau is not None:
        threshold = float(tau)
    else:
        threshold = 0.0
    if difference > threshold:
        return "▲ El modelo prevé una subida"
    if difference < -threshold:
        return "▼ El modelo prevé una baja"
    return "→ El modelo prevé estabilidad"


def show_range_warning(
    logic: AppLogic,
    row: pd.Series | dict[str, Any],
) -> None:
    """Muestra las variables que quedan fuera del rango conocido."""
    outside = logic.out_of_range(row)
    if outside:
        details = "; ".join(
            f"{name}: {values['value']:g} "
            f"(rango {values['min']:g}–{values['max']:g})"
            for name, values in outside.items()
        )
        st.warning(
            f"Valores fuera del rango de entrenamiento más validación: {details}"
        )


def historical_chart(
    data: pd.DataFrame,
    selected: pd.Series,
    prediction: float,
) -> alt.Chart:
    """Construye el histórico interactivo de 60 fechas."""
    target_date = pd.Timestamp(selected["target_date"])
    historical = data.loc[data["target_date"] <= target_date].tail(60).copy()
    chart_data = historical[
        ["target_date", "y_next", "price_t"]
    ].rename(
        columns={
            "target_date": "Fecha",
            "y_next": "Valor real",
            "price_t": "Persistencia",
        }
    )
    real_line = (
        alt.Chart(chart_data)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Fecha:T", title="Fecha"),
            y=alt.Y("Valor real:Q", title="COP/kWh"),
            tooltip=[
                alt.Tooltip("Fecha:T", title="Fecha"),
                alt.Tooltip("Valor real:Q", title="Valor real", format=",.2f"),
            ],
        )
    )
    persistence_line = (
        alt.Chart(chart_data)
        .mark_line(strokeDash=[4, 4], color="#6B7280")
        .encode(
            x="Fecha:T",
            y=alt.Y("Persistencia:Q"),
            tooltip=[
                alt.Tooltip("Fecha:T", title="Fecha"),
                alt.Tooltip(
                    "Persistencia:Q",
                    title="Persistencia",
                    format=",.2f",
                ),
            ],
        )
    )
    forecast = pd.DataFrame(
        {
            "Fecha": [target_date],
            "Pronóstico": [prediction],
        }
    )
    forecast_point = (
        alt.Chart(forecast)
        .mark_point(size=80, filled=True, color="#1F3A5F")
        .encode(
            x="Fecha:T",
            y=alt.Y("Pronóstico:Q"),
            tooltip=[
                alt.Tooltip("Fecha:T", title="Pronóstico para"),
                alt.Tooltip(
                    "Pronóstico:Q",
                    title="Pronóstico",
                    format=",.2f",
                ),
            ],
        )
    )
    return (real_line + persistence_line + forecast_point).properties(
        height=340
    ).interactive()


def render_inicio(error_cases: pd.DataFrame) -> None:
    """Presenta el propósito, los pasos y ejemplos guiados."""
    st.subheader("¿Qué hace esta app?")
    st.write(
        "Pronostica el precio diario de bolsa en COP/kWh para el día siguiente "
        "usando variables disponibles al cierre del día t."
    )
    st.write(
        "Permite comparar el modelo HGB-S1 con la persistencia, revisar casos "
        "históricos y construir escenarios hipotéticos."
    )
    st.write(
        "Todos los datos se leen localmente; la app no consulta APIs ni reentrena."
    )
    st.write("No es asesoría financiera.")

    st.subheader("Cómo usarla")
    col1, col2, col3 = st.columns(3)
    col1.markdown("**1. Elige una fecha**")
    col1.caption("Revise un día real en la pestaña Pronóstico.")
    col2.markdown("**2. Compara**")
    col2.caption("Observe persistencia, pronóstico y valor real.")
    col3.markdown("**3. Explora**")
    col3.caption("Cambia variables o revise los errores conocidos.")

    st.subheader("Ejemplos guiados")
    left, center, right = st.columns(3)
    left.button(
        "↻ Rebote tras festivo",
        key="example_rebote",
        width="stretch",
    )
    center.button(
        "▼ Caída de domingo",
        key="example_domingo",
        width="stretch",
    )
    right.button(
        "✓ Día con mejora",
        key="example_mejora",
        width="stretch",
    )

    if st.session_state.get("example_rebote"):
        st.session_state["selected_date"] = EXAMPLE_DATES["rebote"]
    if st.session_state.get("example_domingo"):
        st.session_state["selected_date"] = EXAMPLE_DATES["domingo"]
    if st.session_state.get("example_mejora"):
        st.session_state["selected_date"] = EXAMPLE_DATES["mejora"]

    st.info(
        "Los ejemplos provienen de `experiments/error_cases_*_v2.csv` "
        "y permiten comprobar la interfaz sin cambiar el modelo.",
        title="Ejemplos locales",
    )
    st.warning(
        "Esta herramienta no es asesoría financiera.",
        icon=":material/warning:",
    )


def render_forecast(
    logic: AppLogic,
    data: pd.DataFrame,
) -> None:
    """Muestra el pronóstico, la comparación y el error típico."""
    partition_by_date = data.set_index(
        data["date"].dt.strftime("%Y-%m-%d")
    )["partition"].to_dict()
    dates = data["date"].dt.strftime("%Y-%m-%d").tolist()
    default_date = st.session_state.get("selected_date")
    if default_date not in dates:
        default_date = dates[-1]

    selected_date_text = st.selectbox(
        "Fecha t (día de origen)",
        options=dates,
        index=dates.index(default_date),
        format_func=lambda value: f"{value} · {partition_by_date[value]}",
        key="selected_date",
    )
    selected_date = pd.Timestamp(selected_date_text)
    selected = data.loc[data["date"] == selected_date].iloc[0]
    target_date = pd.Timestamp(selected["target_date"])

    if selected["partition"] in ("train", "val"):
        st.warning(
            f"El modelo ya vio esta fecha en la partición "
            f"{selected['partition']}.",
            icon=":material/history:",
        )
    else:
        st.info(
            "Esta fecha pertenece a prueba y solo debe interpretarse "
            "como evaluación histórica.",
            icon=":material/science:",
        )
    st.caption(
        f"Pronóstico para t+1: {target_date.date().isoformat()}."
    )

    feature_row = selected.loc[logic.feature_columns]
    try:
        prediction = logic.predict_next(feature_row)
        persistence = logic.persistence(feature_row)
    except (TypeError, ValueError) as error:
        st.error(f"No se pudo calcular el pronóstico: {error}")
        return

    actual_value = float(selected[TARGET_COLUMN])
    difference = prediction - persistence
    difference_pct = (difference / persistence * 100.0) if persistence != 0 else 0.0

    with st.container(horizontal=True):
        st.metric(
            "Persistencia B1",
            f"{persistence:,.2f} COP/kWh",
            border=True,
        )
        st.metric(
            "Pronóstico HGB-S1",
            f"{prediction:,.2f} COP/kWh",
            border=True,
        )
        st.metric(
            "Valor real · informativo",
            f"{actual_value:,.2f} COP/kWh",
            border=True,
        )
    with st.container(horizontal=True):
        st.metric(
            "Diferencia frente a persistencia",
            f"{difference:+,.2f} COP/kWh",
            border=True,
        )
        st.metric(
            "Diferencia relativa",
            f"{difference_pct:+,.2f} %",
            border=True,
        )

    st.subheader(direction_label(prediction, persistence))

    st.subheader("Últimos 60 días")
    st.altair_chart(
        historical_chart(data, selected, prediction),
        alt="Precio real de los últimos 60 días, persistencia y pronóstico marcado",
    )

    predictions = load_test_predictions()
    absolute_errors = (
        pd.to_numeric(
            predictions["pred_HGB-S1"] - predictions["y_real"],
            errors="coerce",
        ).abs()
    )
    p50 = float(absolute_errors.quantile(0.50))
    p80 = float(absolute_errors.quantile(0.80))
    st.subheader("Error típico histórico")
    col1, col2 = st.columns(2)
    col1.metric("Percentil 50 del error absoluto", f"{p50:,.2f} COP/kWh")
    col2.metric("Percentil 80 del error absoluto", f"{p80:,.2f} COP/kWh")
    st.caption(
        "Esto describe errores absolutos históricos de HGB-S1 en prueba; "
        "no es un intervalo de confianza."
    )


def render_scenario(logic: AppLogic, data: pd.DataFrame) -> None:
    """Permite editar las 23 variables y calcular un escenario."""
    dates = data["date"].dt.strftime("%Y-%m-%d").tolist()
    selected_date_text = st.session_state.get("selected_date")
    if selected_date_text not in dates:
        selected_date_text = dates[-1]
    selected_date = pd.Timestamp(selected_date_text)
    selected = data.loc[data["date"] == selected_date].iloc[0]
    feature_row = selected.loc[logic.feature_columns]

    st.caption(
        "Escenario hipotético. El valor real no participa en el cálculo."
    )
    initial = pd.DataFrame(
        {
            "grupo": [
                VARIABLE_GROUPS.get(name, "Otro")
                for name in logic.feature_columns
            ],
            "variable": logic.feature_columns,
            "descripción": [
                VARIABLE_DESCRIPTIONS.get(name, "Variable del modelo.")
                for name in logic.feature_columns
            ],
            "valor": [
                float(feature_row[name]) for name in logic.feature_columns
            ],
        }
    )
    reset_count = st.session_state.get("scenario_reset_count", 0)
    edited = st.data_editor(
        initial,
        hide_index=True,
        num_rows="fixed",
        key=f"scenario_editor_{reset_count}_{selected_date_text}",
        column_config={
            "grupo": st.column_config.TextColumn("Grupo", disabled=True),
            "variable": st.column_config.TextColumn("Variable", disabled=True),
            "descripción": st.column_config.TextColumn(
                "Descripción",
                disabled=True,
            ),
            "valor": st.column_config.NumberColumn(
                "Valor editable",
                format="%.6f",
            ),
        },
        width="stretch",
    )

    if st.button(
        "Restablecer escenario",
        key="reset_scenario",
        icon=":material/restart_alt:",
    ):
        st.session_state["scenario_reset_count"] = reset_count + 1
        st.rerun()

    try:
        scenario = dict(zip(edited["variable"], edited["valor"], strict=True))
        original_prediction = logic.predict_next(feature_row)
        scenario_prediction = logic.predict_next(scenario)
        scenario_persistence = logic.persistence(scenario)
        show_range_warning(logic, scenario)
    except (TypeError, ValueError) as error:
        st.error(f"Revisa las entradas: {error}")
        return

    left, right = st.columns(2)
    with left:
        st.metric(
            "Pronóstico original",
            f"{original_prediction:,.2f} COP/kWh",
            border=True,
        )
    with right:
        st.metric(
            "Pronóstico del escenario",
            f"{scenario_prediction:,.2f} COP/kWh",
            delta=f"{scenario_prediction - original_prediction:+,.2f} COP/kWh",
            border=True,
        )
    st.caption(
        f"Persistencia del escenario: {scenario_persistence:,.2f} COP/kWh."
    )


def render_model_card(logic: AppLogic) -> None:
    """Presenta la tarjeta del modelo y las cifras de prueba."""
    st.subheader("Tarjeta del modelo")
    card = logic.model_card
    left, right = st.columns(2)
    with left:
        st.metric("Algoritmo", card["model"], border=True)
        st.metric("Conjunto de variables", card["feature_set"], border=True)
        st.metric("Semillas", ", ".join(map(str, card["seeds"])), border=True)
    with right:
        st.metric("Objetivo", "Cambio respecto de hoy", border=True)
        st.metric("Pérdida", card["loss"], border=True)
        st.metric(
            "Fecha de corte",
            str(logic.config["data_cutoff"]),
            border=True,
        )
    st.caption(
        f"Versión scikit-learn: {card['versions']['scikit_learn']} · "
        f"variables: {len(card['variables_in_order'])}."
    )

    pipeline_path = ROOT / "figures" / "fig2_pipeline.png"
    if pipeline_path.exists():
        st.image(
            pipeline_path,
            alt="Diagrama del proceso de preparación y modelado",
            width="stretch",
        )
    else:
        st.info("La figura del pipeline no está disponible.")

    st.subheader("Cifras de prueba")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE HGB-S1", "38,2 COP/kWh", border=True)
    c2.metric("MAE persistencia B1", "40,7 COP/kWh", border=True)
    c3.metric("ρ", "0,938", "IC 95 %: 0,919–0,956", border=True)
    st.warning(
        "El criterio de mejora mínima del 10 % NO se alcanzó.",
        icon=":material/error:",
    )
    with st.expander("¿Qué significa ρ?"):
        st.write(
            "ρ divide el MAE del modelo entre el MAE de la persistencia. "
            "Un valor de 0,938 significa que el modelo tuvo aproximadamente "
            "6,2 % menos error en prueba que repetir el precio de hoy."
        )


def render_errors() -> None:
    """Presenta los 20 casos y los límites conocidos."""
    st.subheader("Casos de error")
    try:
        cases = load_error_cases()
    except (FileNotFoundError, KeyError, ValueError, OSError) as error:
        st.error(f"No fue posible cargar los casos de error: {error}")
        return

    selection_options = ["Todos"] + sorted(cases["selection"].unique().tolist())
    selection = st.selectbox(
        "Filtrar por tipo de selección",
        selection_options,
        key="error_selection",
    )
    filtered = cases if selection == "Todos" else cases.loc[
        cases["selection"].eq(selection)
    ]
    table = filtered[
        [
            "selection",
            "target_date",
            "y_real",
            "persistencia",
            "pred_HGB-S1",
            "abs_error_HGB-S1",
            "error_HGB-S1",
            "tipo_dia",
        ]
    ].rename(
        columns={
            "selection": "Selección",
            "target_date": "Fecha objetivo",
            "y_real": "Real",
            "persistencia": "Persistencia",
            "pred_HGB-S1": "HGB-S1",
            "abs_error_HGB-S1": "Error absoluto",
            "error_HGB-S1": "Error firmado",
            "tipo_dia": "Tipo de día",
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        alt="Tabla de 20 casos de error filtrada por tipo de selección",
        column_config={
            "Fecha objetivo": st.column_config.DatetimeColumn(
                "Fecha objetivo",
                format="YYYY-MM-DD",
            ),
            "Real": st.column_config.NumberColumn(
                "Real",
                format="%.2f COP/kWh",
            ),
            "Persistencia": st.column_config.NumberColumn(
                "Persistencia",
                format="%.2f COP/kWh",
            ),
            "HGB-S1": st.column_config.NumberColumn(
                "HGB-S1",
                format="%.2f COP/kWh",
            ),
            "Error absoluto": st.column_config.NumberColumn(
                "Error absoluto",
                format="%.2f COP/kWh",
            ),
            "Error firmado": st.column_config.NumberColumn(
                "Error firmado",
                format="%+.2f COP/kWh",
            ),
        },
        width="stretch",
    )

    st.subheader("Límites")
    st.markdown(
        "- ERA5 representa el clima en una resolución aproximada de 25 km.\n"
        "- XM puede publicar los datos con un rezago cercano a 7 días.\n"
        "- El modelo subestima saltos asociados a cambios de calendario "
        "como fin de semana y festivos.\n"
        "- Este pronóstico no es asesoría financiera."
    )


def render_data_credits(logic: AppLogic) -> None:
    """Presenta fuentes, licencias y corte."""
    st.subheader("Fuentes")
    st.markdown(
        "- **XM / Sinergox:** precio de bolsa, demanda, aportes y volumen útil.\n"
        "- **Open-Meteo / ERA5:** temperatura y precipitación en seis puntos "
        "colombianos."
    )
    st.subheader("Licencias y atribución")
    st.markdown(
        "- Weather data by Open-Meteo.com\n"
        "- Licencia de clima: CC BY 4.0\n"
        "- Datos XM: uso con atribución a XM; la licencia específica debe "
        "confirmarse."
    )
    st.metric(
        "Fecha de corte",
        str(logic.config["data_cutoff"]),
        border=True,
    )
    repository_url = logic.config.get("repository", {}).get("url")
    if repository_url:
        st.link_button(
            "Abrir el repositorio",
            repository_url,
            icon=":material/open_in_new:",
        )
    else:
        st.caption("No hay un enlace al repositorio configurado.")


def main() -> None:
    """Construye la interfaz principal."""
    st.set_page_config(
        page_title="Pronóstico del precio de bolsa",
        page_icon=":material/bolt:",
        layout="wide",
    )
    st.title("Pronóstico del precio de bolsa")
    st.warning(
        "Criterio del 10 % no alcanzado: ρ = 0,938 "
        "(MAE 38,2 frente a 40,7 COP/kWh). "
        "Esta herramienta no es asesoría financiera.",
        icon=":material/warning:",
    )

    try:
        logic = load_logic()
        data = load_dashboard_data(tuple(logic.feature_columns))
    except (FileNotFoundError, KeyError, ValueError, OSError) as error:
        st.error(f"No fue posible cargar el prototipo local: {error}")
        st.stop()
    if data.empty:
        st.info("No hay datos disponibles para mostrar.")
        st.stop()

    tab_inicio, tab_forecast, tab_scenario, tab_model, tab_errors, tab_data = (
        st.tabs(
            [
                "Inicio",
                "Pronóstico",
                "Escenario",
                "Sobre el modelo",
                "Errores y límites",
                "Datos y créditos",
            ]
        )
    )
    with tab_inicio:
        try:
            render_inicio(load_error_cases())
        except (FileNotFoundError, KeyError, ValueError, OSError) as error:
            st.error(f"No fue posible cargar los ejemplos locales: {error}")
    with tab_forecast:
        render_forecast(logic, data)
    with tab_scenario:
        render_scenario(logic, data)
    with tab_model:
        render_model_card(logic)
    with tab_errors:
        render_errors()
    with tab_data:
        render_data_credits(logic)


if __name__ == "__main__":
    main()
