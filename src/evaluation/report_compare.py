"""Genera un reporte de comparación leyendo solo los JSON del experimento."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any


ALGORITHMS = ("RF", "HGB")
FEATURE_SETS = ("S0", "S1", "S2")
TIE_THRESHOLD = 0.02


def _saved_metric(
    result: dict[str, Any],
    metric: str,
    missing: list[str],
) -> dict[str, float] | None:
    """Obtiene media y desviación guardadas, sin recomputar métricas."""
    summary = result.get("summary", {})
    values = summary.get(metric)
    if not isinstance(values, dict) or not {
        "mean",
        "std",
    }.issubset(values):
        missing.append(
            f"{result.get('algorithm', '?')}/{result.get('feature_set', '?')}: "
            f"summary.{metric}.mean/std"
        )
        return None
    return values


def _format_stat(
    result: dict[str, Any],
    metric: str,
    missing: list[str],
    digits: int = 3,
    percent: bool = False,
) -> str:
    """Formatea una estadística ya guardada en el JSON."""
    values = _saved_metric(result, metric, missing)
    if values is None:
        return "NO GUARDADO"
    mean = float(values["mean"])
    deviation = float(values["std"])
    if percent:
        return f"{mean:.1%} +/- {deviation:.1%}"
    return f"{mean:.{digits}f} +/- {deviation:.{digits}f}"


def _rho_count(
    result: dict[str, Any],
    missing: list[str],
) -> tuple[int, int] | None:
    """Cuenta ejecuciones cuyo rho global guardado es menor que uno."""
    runs = result.get("seed_results")
    if not isinstance(runs, list):
        missing.append(
            f"{result.get('algorithm', '?')}/{result.get('feature_set', '?')}: "
            "seed_results"
        )
        return None
    values: list[float] = []
    for run in runs:
        rho = run.get("validation_metrics", {}).get("rho")
        if rho is None:
            missing.append(
                f"{result.get('algorithm', '?')}/{result.get('feature_set', '?')}: "
                "seed_results[].validation_metrics.rho"
            )
            return None
        values.append(float(rho))
    return sum(value < 1 for value in values), len(values)


def _select_from_saved_scores(
    results: list[dict[str, Any]],
    frozen_candidate: dict[str, Any] | None,
    missing: list[str],
) -> dict[str, Any] | None:
    """Aplica la regla guardada usando rho anual y conteos de variables."""
    scores: dict[str, float] = {}
    feature_counts: dict[str, int] = {}
    for result in results:
        feature_set = result.get("feature_set")
        summary = _saved_metric(result, "mean_year_rho", missing)
        if feature_set not in FEATURE_SETS:
            missing.append(f"feature_set inesperado o ausente: {feature_set!r}")
            continue
        if summary is None or result.get("feature_count") is None:
            missing.append(f"{feature_set}: rho anual medio o feature_count")
            continue
        scores[feature_set] = float(summary["mean"])
        feature_counts[feature_set] = int(result["feature_count"])

    if set(scores) != set(FEATURE_SETS):
        return None
    best_score = min(scores.values())
    within_tolerance = [
        feature_set
        for feature_set, score in scores.items()
        if score - best_score < TIE_THRESHOLD
    ]
    selected = min(
        within_tolerance,
        key=lambda feature_set: (
            feature_counts[feature_set],
            scores[feature_set],
        ),
    )
    frozen_set = (
        frozen_candidate.get("feature_set")
        if isinstance(frozen_candidate, dict)
        else None
    )
    return {
        "scores": scores,
        "feature_counts": feature_counts,
        "best_score": best_score,
        "within_tolerance": within_tolerance,
        "selected_by_rule": selected,
        "frozen_set": frozen_set,
        "frozen_matches_rule": frozen_set == selected,
        "s0_within_tolerance": "S0" in within_tolerance,
    }


def _format_selection_section(
    comparison: dict[str, Any],
    frozen: dict[str, Any],
    missing: list[str],
) -> list[str]:
    """Resume puntajes, diferencias y decisión congelada por algoritmo."""
    lines = [
        "## 2. Aplicacion de la regla de seleccion",
        "",
        (
            "Se usa rho anual medio guardado (2023 y 2024 con igual peso, "
            "promedio de semillas). Entre conjuntos a menos de 0,02 del "
            "minimo, se elige el de menos variables; la tolerancia es estricta."
        ),
        "",
    ]
    all_results = comparison.get("results", [])
    for algorithm in ALGORITHMS:
        algorithm_results = [
            result
            for result in all_results
            if result.get("algorithm") == algorithm
        ]
        frozen_candidate = frozen.get("candidates", {}).get(algorithm)
        decision = _select_from_saved_scores(
            algorithm_results,
            frozen_candidate,
            missing,
        )
        lines.extend(
            [
                f"### {algorithm}",
                "",
                "| Set | rho anual medio (media +/- desv.) | Diferencia vs. mejor | Variables | A menos de 0,02 | Congelado |",
                "|---|---:|---:|---:|---|---|",
            ]
        )
        if decision is None:
            lines.extend(
                [
                    "| S0 | NO GUARDADO | NO GUARDADO | NO GUARDADO | NO GUARDADO | NO GUARDADO |",
                    "| S1 | NO GUARDADO | NO GUARDADO | NO GUARDADO | NO GUARDADO | NO GUARDADO |",
                    "| S2 | NO GUARDADO | NO GUARDADO | NO GUARDADO | NO GUARDADO | NO GUARDADO |",
                    "",
                    "No se puede aplicar la regla: faltan puntajes o conteos guardados.",
                    "",
                ]
            )
            continue

        result_by_set = {
            result["feature_set"]: result for result in algorithm_results
        }
        for feature_set in FEATURE_SETS:
            result = result_by_set[feature_set]
            score = decision["scores"][feature_set]
            delta = score - decision["best_score"]
            lines.append(
                f"| {feature_set} | "
                f"{_format_stat(result, 'mean_year_rho', missing, digits=4)} | "
                f"{delta:.4f} | {decision['feature_counts'][feature_set]} | "
                f"{'Si' if feature_set in decision['within_tolerance'] else 'No'} | "
                f"{'Si' if feature_set == decision['frozen_set'] else 'No'} |"
            )
        pairwise = (
            ("S0", "S1"),
            ("S0", "S2"),
            ("S1", "S2"),
        )
        differences = "; ".join(
            f"|rho({left}) - rho({right})| = "
            f"{abs(decision['scores'][left] - decision['scores'][right]):.4f}"
            for left, right in pairwise
        )
        s0_status = (
            "Si" if decision["s0_within_tolerance"] else "No"
        )
        consistency = (
            "coincide"
            if decision["frozen_matches_rule"]
            else "NO coincide"
        )
        lines.extend(
            [
                "",
                f"Diferencias entre pares: {differences}.",
                (
                    f"Regla: gana {decision['selected_by_rule']}; el candidato "
                    f"congelado es {decision['frozen_set']} y {consistency} "
                    "con la aplicacion a los puntajes guardados."
                ),
                (
                    f"S0 dentro de 0,02 del mejor: {s0_status}. "
                    f"Conjuntos dentro de tolerancia: "
                    f"{', '.join(decision['within_tolerance'])}."
                ),
                "",
            ]
        )
    return lines


def _format_rolling_section(
    comparison: dict[str, Any],
    frozen: dict[str, Any],
    missing: list[str],
) -> list[str]:
    """Imprime folds guardados para los dos candidatos congelados."""
    lines = [
        "## 3. Rolling-origin de los candidatos congelados",
        "",
        (
            "Los rangos y rho se leen de rolling_origin en el JSON. La "
            "clasificacion usa el period_group guardado: mayoritariamente "
            "en validacion o mayoritariamente dentro de train."
        ),
        "",
    ]
    all_results = comparison.get("results", [])
    for algorithm in ALGORITHMS:
        candidate = frozen.get("candidates", {}).get(algorithm)
        feature_set = (
            candidate.get("feature_set")
            if isinstance(candidate, dict)
            else None
        )
        result = next(
            (
                item
                for item in all_results
                if item.get("algorithm") == algorithm
                and item.get("feature_set") == feature_set
            ),
            None,
        )
        lines.extend([f"### {algorithm} - {feature_set or 'candidato no guardado'}", ""])
        if result is None:
            missing.append(f"{algorithm}: resultado rolling del candidato congelado")
            lines.extend(["Datos rolling no guardados para este candidato.", ""])
            continue

        rolling = result.get("rolling_origin", {})
        folds = rolling.get("folds")
        if not isinstance(folds, list):
            missing.append(f"{algorithm}/{feature_set}: rolling_origin.folds")
            lines.extend(["Datos rolling no guardados para este candidato.", ""])
            continue
        for group, heading in (
            ("mostly_training", "Ventanas mayoritariamente dentro de train"),
            ("mostly_validation", "Ventanas mayoritariamente en val"),
        ):
            lines.extend(
                [
                    f"**{heading}**",
                    "",
                    "| Pliegue | Entrenamiento | Ventana de prueba | Fraccion dentro de val | rho |",
                    "|---:|---|---|---:|---:|",
                ]
            )
            selected_folds = [
                fold for fold in folds if fold.get("period_group") == group
            ]
            for fold in selected_folds:
                required = (
                    "training_start",
                    "training_end",
                    "evaluation_start",
                    "evaluation_end",
                    "validation_fraction",
                    "rho",
                )
                if any(fold.get(key) is None for key in required):
                    missing.append(f"{algorithm}/{feature_set}: campos de rolling fold")
                    continue
                lines.append(
                    f"| {fold['fold']} | {fold['training_start']} a "
                    f"{fold['training_end']} | {fold['evaluation_start']} a "
                    f"{fold['evaluation_end']} | "
                    f"{float(fold['validation_fraction']):.1%} | "
                    f"{float(fold['rho']):.4f} |"
                )
            group_summary = rolling.get("rho_by_period_group", {}).get(group, {})
            mean_rho = group_summary.get("mean_rho")
            fold_count = group_summary.get("fold_count")
            if mean_rho is None or fold_count is None:
                missing.append(
                    f"{algorithm}/{feature_set}: "
                    f"rolling_origin.rho_by_period_group.{group}"
                )
                lines.append("| - | Resumen rho medio no guardado | - | - | - |")
            else:
                lines.append(
                    f"| - | Resumen: {fold_count} pliegues | - | - | "
                    f"rho medio {float(mean_rho):.4f} |"
                )
            lines.append("")
    return lines


def _format_subgroup_section(
    comparison: dict[str, Any],
    frozen: dict[str, Any],
    missing: list[str],
) -> list[str]:
    """Lista rho guardado por regimen hidrico y tipo de dia en val."""
    lines = [
        "## 4. rho por subgrupo en val",
        "",
        "Valores informativos guardados para cada candidato congelado.",
        "",
    ]
    saved_candidates = comparison.get("candidates", {})
    for algorithm in ALGORITHMS:
        candidate = frozen.get("candidates", {}).get(algorithm, {})
        feature_set = candidate.get("feature_set")
        subgroup_data = saved_candidates.get(algorithm, {})
        lines.extend([f"### {algorithm} - {feature_set or 'candidato no guardado'}", ""])
        if subgroup_data.get("feature_set") != feature_set:
            missing.append(
                f"{algorithm}: rho por subgrupo del conjunto congelado {feature_set}"
            )
            lines.extend(["Subgrupos no guardados o no corresponden al candidato.", ""])
            continue
        metrics = subgroup_data.get("validation_rho_by_subgroup")
        if not isinstance(metrics, dict):
            missing.append(f"{algorithm}: validation_rho_by_subgroup")
            lines.extend(["Subgrupos no guardados.", ""])
            continue
        for label, key in (
            ("Regimen hidrico", "hydro_regime"),
            ("Tipo de dia", "tipo_dia"),
        ):
            groups = metrics.get(key)
            if not isinstance(groups, dict):
                missing.append(f"{algorithm}: validation_rho_by_subgroup.{key}")
                lines.append(f"**{label}:** datos no guardados.")
                continue
            lines.extend(
                [
                    f"**{label}**",
                    "",
                    "| Grupo | rho |",
                    "|---|---:|",
                ]
            )
            lines.extend(
                f"| {group} | {float(rho):.4f} |"
                for group, rho in groups.items()
            )
            lines.append("")
    return lines


def _format_execution_counts(
    comparison: dict[str, Any],
    missing: list[str],
) -> list[str]:
    """Cuenta rho global menor que uno en las 30 corridas guardadas."""
    lines = [
        "## 5. Ejecuciones con rho global < 1",
        "",
        "| Algoritmo | Set | Ejecuciones rho < 1 | Total guardado |",
        "|---|---|---:|---:|",
    ]
    all_results = comparison.get("results", [])
    for algorithm in ALGORITHMS:
        for feature_set in FEATURE_SETS:
            result = next(
                (
                    item
                    for item in all_results
                    if item.get("algorithm") == algorithm
                    and item.get("feature_set") == feature_set
                ),
                None,
            )
            if result is None:
                missing.append(f"{algorithm}/{feature_set}: resultados por semilla")
                lines.append(f"| {algorithm} | {feature_set} | NO GUARDADO | - |")
                continue
            count = _rho_count(result, missing)
            if count is None:
                lines.append(f"| {algorithm} | {feature_set} | NO GUARDADO | - |")
            else:
                lines.append(
                    f"| {algorithm} | {feature_set} | {count[0]} | {count[1]} |"
                )
    lines.append("")
    return lines


def build_report(
    comparison: dict[str, Any],
    frozen: dict[str, Any],
) -> str:
    """Construye el reporte exclusivamente con datos ya guardados."""
    missing: list[str] = []
    lines = [
        f"# Comparacion de modelos - {date.today().isoformat()}",
        "",
        "Fuentes: `experiments/compare_models_2026-11-26.json` y "
        "`experiments/frozen_candidates.json`.",
        "",
        "## 1. Metricas de validacion por algoritmo y conjunto",
        "",
        (
            "Las medias y desviaciones se leen de los resumenes de las cinco "
            "semillas. El conteo rolling corresponde al fold reportado con "
            "hiperparametros de semilla 42, no es una media entre semillas."
        ),
        "",
        "| Algoritmo | Set | MAE | Mediana AE | rho global | rho 2023 | rho 2024 | rho anual medio | Fraccion top-30 | MAE sin top-30 | Pliegues rolling rho<1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_results = comparison.get("results", [])
    metric_columns = (
        ("mae_cop_kwh", 3, False),
        ("median_absolute_error_cop_kwh", 3, False),
        ("rho", 4, False),
        ("rho_2023", 4, False),
        ("rho_2024", 4, False),
        ("mean_year_rho", 4, False),
        ("top_30_absolute_error_fraction", 2, True),
        ("mae_without_top_30_cop_kwh", 3, False),
    )
    for algorithm in ALGORITHMS:
        for feature_set in FEATURE_SETS:
            result = next(
                (
                    item
                    for item in all_results
                    if item.get("algorithm") == algorithm
                    and item.get("feature_set") == feature_set
                ),
                None,
            )
            if result is None:
                missing.append(f"{algorithm}/{feature_set}: resumen de metricas")
                lines.append(
                    f"| {algorithm} | {feature_set} | "
                    + " | ".join(["NO GUARDADO"] * 9)
                    + " |"
                )
                continue
            values = [
                _format_stat(result, key, missing, digits, percent)
                for key, digits, percent in metric_columns
            ]
            rolling_count = result.get("rolling_origin", {}).get(
                "folds_with_rho_below_1"
            )
            if rolling_count is None:
                missing.append(
                    f"{algorithm}/{feature_set}: "
                    "rolling_origin.folds_with_rho_below_1"
                )
                rolling_text = "NO GUARDADO"
            else:
                rolling_text = str(rolling_count)
            lines.append(
                f"| {algorithm} | {feature_set} | "
                + " | ".join(values)
                + f" | {rolling_text} |"
            )
    lines.extend(["", *_format_selection_section(comparison, frozen, missing)])
    lines.extend(_format_rolling_section(comparison, frozen, missing))
    lines.extend(_format_subgroup_section(comparison, frozen, missing))
    lines.extend(_format_execution_counts(comparison, missing))
    if missing:
        lines.extend(
            [
                "## Datos no guardados",
                "",
                "No se recalcularon ni imputaron estos valores:",
                "",
                *[f"- {item}" for item in dict.fromkeys(missing)],
                "",
            ]
        )
    else:
        lines.extend(["## Datos no guardados", "", "Ninguno de los solicitados.", ""])
    return "\n".join(lines)


def run_report(project_root: Path) -> Path:
    """Lee los dos JSON permitidos y guarda un nuevo Markdown."""
    experiments_dir = project_root / "experiments"
    comparison_path = experiments_dir / "compare_models_2026-11-26.json"
    frozen_path = experiments_dir / "frozen_candidates.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    report = build_report(comparison, frozen)
    report_path = experiments_dir / f"report_compare_{date.today().isoformat()}.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main() -> None:
    """Genera e imprime el reporte, sin entrenar ni abrir datos tabulares."""
    root = Path(__file__).resolve().parents[2]
    report_path = run_report(root)
    report = report_path.read_text(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(report)
    sys.stdout.write(f"\nReporte guardado en {report_path.relative_to(root)}\n")


if __name__ == "__main__":
    main()
