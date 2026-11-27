"""Genera figuras de reporte leyendo datos y artefactos ya guardados."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "gray": "#666666",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"No se sobrescribe una figura existente: {path}")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _partition_spans(config: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    return [
        ("Entrenamiento", "train", COLORS["sky"], 0.18),
        ("Validación", "val", COLORS["yellow"], 0.18),
        ("Prueba", "test", COLORS["orange"], 0.16),
    ]


def _figure_price_series(root: Path, output: Path, config: dict[str, Any]) -> None:
    daily = pd.read_csv(
        root / "data" / "interim" / "daily_wide.csv",
        usecols=["date", "PPPrecBolsNaci"],
        parse_dates=["date"],
    ).dropna(subset=["PPPrecBolsNaci"])
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    partition_config = config["partitions"]
    for label, key, color, alpha in _partition_spans(config):
        start = pd.Timestamp(partition_config[key]["start"])
        end = pd.Timestamp(partition_config[key]["end"])
        ax.axvspan(start, end, color=color, alpha=alpha, label=label, linewidth=0)
    ax.plot(
        daily["date"],
        daily["PPPrecBolsNaci"],
        color="#333333",
        linewidth=0.55,
        label="Precio diario",
        zorder=2,
    )
    highest = daily.nlargest(10, "PPPrecBolsNaci")
    ax.scatter(
        highest["date"],
        highest["PPPrecBolsNaci"],
        color=COLORS["purple"],
        edgecolor="white",
        linewidth=0.35,
        s=19,
        label="10 precios más altos",
        zorder=3,
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Precio de bolsa (COP/kWh)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7)
    _save(fig, output)


def _extract_rho_by_year(result: dict[str, Any], baseline: bool) -> dict[str, float]:
    if baseline:
        values = result["metrics"]["rho_by_year"]
        return {str(year): float(value) for year, value in values.items()}
    values = result["subgroups_mean"]["rho_by_year"]
    return {
        str(year): float(metric["mean"])
        for year, metric in values.items()
    }


def _figure_test_rho(root: Path, output: Path) -> None:
    final = _read_json(root / "experiments" / "final_test_2026-11-26.json")
    post = _read_json(root / "experiments" / "post_test_2026-11-26.json")
    results = final["results"]
    labels = ["B0", "B1", "B2", "RF-S1", "HGB-S1"]
    spanish_model_labels = [
        "Media (B0)",
        "Persistencia (B1)",
        "Ridge (B2)",
        "RF-S1",
        "HGB-S1",
    ]
    bootstrap = post["bootstrap"]["models"]["14"]
    overall = []
    lower = []
    upper = []
    for label in labels:
        if label in ("RF-S1", "HGB-S1"):
            algorithm = label.split("-")[0]
            saved = bootstrap[algorithm]["rho_vs_B1"]
            overall.append(float(saved["estimate"]))
            lower.append(float(saved["estimate"] - saved["ci_95_percentile"][0]))
            upper.append(float(saved["ci_95_percentile"][1] - saved["estimate"]))
        else:
            overall.append(float(results[label]["metrics"]["rho"]))
            lower.append(0.0)
            upper.append(0.0)

    fig, (ax_all, ax_year) = plt.subplots(
        1, 2, figsize=(7, 3.6), constrained_layout=True
    )
    colors = [
        COLORS["gray"],
        COLORS["blue"],
        COLORS["sky"],
        COLORS["orange"],
        COLORS["green"],
    ]
    positions = np.arange(len(labels))
    ax_all.bar(
        positions,
        overall,
        color=colors,
        width=0.68,
        yerr=np.asarray([lower, upper]),
        capsize=3,
        error_kw={"elinewidth": 0.8, "ecolor": "#222222"},
    )
    ax_all.axhline(1.0, color="#555555", linestyle="--", linewidth=0.8)
    ax_all.set_xticks(positions, spanish_model_labels, rotation=30, ha="right")
    ax_all.tick_params(axis="x", labelsize=7)
    ax_all.set_ylabel("ρ frente a persistencia")
    ax_all.set_xlabel("Modelo (prueba)")
    ax_all.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax_all.text(
        0.02,
        0.98,
        "IC 95 % bootstrap, bloques de 14 días",
        transform=ax_all.transAxes,
        fontsize=6,
        va="top",
    )

    years = ("2025", "2026")
    width = 0.16
    for model_index, label in enumerate(labels):
        model = results[label]
        year_values = _extract_rho_by_year(
            model, baseline=label in ("B0", "B1", "B2")
        )
        values = [year_values[year] for year in years]
        offsets = (model_index - (len(labels) - 1) / 2) * width
        ax_year.bar(
            np.arange(len(years)) + offsets,
            values,
            width,
            color=colors[model_index],
            label=spanish_model_labels[model_index],
        )
    ax_year.axhline(1.0, color="#555555", linestyle="--", linewidth=0.8)
    ax_year.set_xticks(np.arange(len(years)), years)
    ax_year.set_xlabel("Año")
    ax_year.set_ylabel("ρ frente a persistencia")
    ax_year.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax_year.legend(frameon=False, fontsize=6.5, ncol=2)
    _save(fig, output)


def _figure_permutation(root: Path, output: Path) -> None:
    result = _read_json(
        root
        / "experiments"
        / "permutation_importance_2026-11-27_v2.json"
    )
    groups = result["feature_groups"]
    group_names = ["Precio", "Demanda", "Calendario", "Hidrología"]
    group_keys = ["price", "demand", "calendar", "hydro"]
    group_values = [
        float(groups[key]["mae_increase_cop_kwh"]["mean"])
        for key in group_keys
    ]
    feature_rows = []
    for name in ("price_top_3_without_anchor", "hydro"):
        for column, detail in result["feature_importance"][name].items():
            feature_rows.append(
                (column, float(detail["mae_increase_cop_kwh"]["mean"]), name)
            )
    feature_rows.sort(key=lambda row: row[1])

    fig, (ax_groups, ax_features) = plt.subplots(
        2, 1, figsize=(3.4, 4.8), constrained_layout=True
    )
    ax_groups.barh(
        group_names,
        group_values,
        color=[COLORS["blue"], COLORS["orange"], COLORS["purple"], COLORS["green"]],
    )
    ax_groups.axvline(0, color="#333333", linewidth=0.7)
    ax_groups.set_xlabel("Aumento del MAE (COP/kWh)")
    ax_groups.set_ylabel("Grupo permutado")
    ax_groups.tick_params(axis="y", labelsize=7)
    ax_groups.grid(axis="x", color="#dddddd", linewidth=0.45)

    spanish_labels = {
        "price_lag_1": "Precio rezago 1",
        "price_lag_2": "Precio rezago 2",
        "price_lag_3": "Precio rezago 3",
        "price_lag_6": "Precio rezago 6",
        "price_mean_7d": "Media precio 7 d",
        "price_mean_14d": "Media precio 14 d",
        "price_mean_30d": "Media precio 30 d",
        "price_std_7d": "Desv. precio 7 d",
        "price_std_30d": "Desv. precio 30 d",
        "price_max_30d": "Máximo precio 30 d",
        "aportes_t": "Aportes diarios",
        "aportes_media_hist_t": "Media histórica aportes",
        "aportes_ratio_t": "Razón aportes/media",
        "aportes_ratio_mean_7d": "Razón media 7 d",
        "aportes_ratio_mean_30d": "Razón media 30 d",
        "volumen_util_t": "Volumen útil",
        "volumen_util_change_7d": "Cambio volumen 7 d",
    }
    feature_labels = [spanish_labels.get(row[0], row[0]) for row in feature_rows]
    feature_values = [row[1] for row in feature_rows]
    feature_colors = [
        COLORS["orange"] if row[2] == "price_top_3_without_anchor" else COLORS["green"]
        for row in feature_rows
    ]
    ax_features.barh(feature_labels, feature_values, color=feature_colors)
    ax_features.axvline(0, color="#333333", linewidth=0.7)
    ax_features.set_xlabel("Aumento del MAE (COP/kWh)")
    ax_features.set_ylabel("Variable")
    ax_features.tick_params(axis="y", labelsize=5.8)
    ax_features.grid(axis="x", color="#dddddd", linewidth=0.45)
    _save(fig, output)


def _figure_error_time(root: Path, output: Path) -> None:
    predictions_path = (
        root
        / "experiments"
        / "predictions"
        / "final_test_2026-11-26.csv"
    )
    predictions = pd.read_csv(
        predictions_path,
        usecols=["target_date", "y_real", "persistencia", "pred_HGB-S1"],
        parse_dates=["target_date"],
    ).sort_values("target_date")
    predictions["error_B1"] = (
        predictions["y_real"] - predictions["persistencia"]
    ).abs()
    predictions["error_HGB"] = (
        predictions["y_real"] - predictions["pred_HGB-S1"]
    ).abs()
    fig, ax = plt.subplots(figsize=(7, 3.2), constrained_layout=True)
    ax.plot(
        predictions["target_date"],
        predictions["error_B1"].rolling(30, min_periods=30).mean(),
        color=COLORS["orange"],
        linewidth=1.0,
        label="Persistencia (B1)",
    )
    ax.plot(
        predictions["target_date"],
        predictions["error_HGB"].rolling(30, min_periods=30).mean(),
        color=COLORS["blue"],
        linewidth=1.0,
        label="HGB-S1",
    )
    ax.set_xlabel("Fecha objetivo")
    ax.set_ylabel("Media móvil de 30 días de |error| (COP/kWh)")
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.legend(frameon=False)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=30, ha="right")
    _save(fig, output)


def _figure_pipeline(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.7), constrained_layout=True)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    top = [
        "API XM +\nOpen-Meteo",
        "Alineación\ntemporal",
        "53 variables",
        "Partición\ncronológica",
        "Líneas base\n+ RF / HGB",
    ]
    bottom = [
        "Prototipo",
        "Prueba\nuna vez",
        "Reajuste\ntrain + val",
        "Selección\npor ρ",
    ]
    x_top = [1.0, 3.0, 5.0, 7.0, 9.0]
    x_bottom = [1.7, 4.0, 6.3, 8.6]

    def node(x: float, y: float, text: str, color: str) -> None:
        box = FancyBboxPatch(
            (x - 0.78, y - 0.34),
            1.56,
            0.68,
            boxstyle="round,pad=0.06,rounding_size=0.08",
            facecolor=color,
            edgecolor="#333333",
            linewidth=0.75,
        )
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=7.6, color="#111111")

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=0.8,
                color="#444444",
                connectionstyle="arc3,rad=0",
            )
        )

    top_colors = [COLORS["sky"], COLORS["sky"], COLORS["purple"], COLORS["yellow"], COLORS["green"]]
    for x, text, color in zip(x_top, top, top_colors):
        node(x, 2.85, text, color)
    for left, right in zip(x_top[:-1], x_top[1:]):
        arrow((left + 0.8, 2.85), (right - 0.8, 2.85))

    for x, text in zip(x_bottom, bottom):
        node(x, 0.9, text, COLORS["sky"] if text == "Prototipo" else COLORS["yellow"])
    arrow((9.0, 2.45), (8.6, 1.3))
    for left, right in zip(x_bottom[:0:-1], x_bottom[-2::-1]):
        arrow((left - 0.8, 0.9), (right + 0.8, 0.9))
    _save(fig, output)


def make_figures(project_root: Path) -> list[Path]:
    """Crea las cinco figuras sin entrenar ni escribir sobre fuentes."""
    output_dir = project_root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / "fig1_serie_precio.png",
        output_dir / "fig3_rho_prueba.png",
        output_dir / "fig_permutacion_v2.png",
        output_dir / "fig_error_tiempo.png",
        output_dir / "fig2_pipeline.png",
    ]
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"No se sobrescribe una figura existente: {path}")

    config = yaml.safe_load(
        (project_root / "config" / "config.yaml").read_text(encoding="utf-8")
    )
    _figure_price_series(project_root, outputs[0], config)
    _figure_test_rho(project_root, outputs[1])
    _figure_permutation(project_root, outputs[2])
    _figure_error_time(project_root, outputs[3])
    _figure_pipeline(outputs[4])
    return outputs


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    for path in make_figures(root):
        print(f"Figura guardada: {path.relative_to(root)} (300 dpi)")


if __name__ == "__main__":
    main()
