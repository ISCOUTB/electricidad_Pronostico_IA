"""Pruebas de lectura limitada a entrenamiento y validación en what-if."""

from pathlib import Path

import pandas as pd

from src.models.what_if import run_what_if


ROOT = Path(__file__).resolve().parents[1]


def test_what_if_never_opens_test_csv(monkeypatch):
    """Ejecuta what-if y falla si la lógica intenta leer cualquier test.csv."""
    original_read_csv = pd.read_csv
    opened: list[str] = []

    def guarded_read_csv(filepath, *args, **kwargs):
        opened.append(str(filepath))
        if Path(filepath).name == "test.csv":
            raise AssertionError("what-if no debe abrir test.csv.")
        return original_read_csv(filepath, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", guarded_read_csv)
    result = run_what_if(ROOT, "S0")

    assert result["feature_set"] == "S0"
    assert all(
        pd.notna(result[key])
        for key in ("rho_global", "rho_2023", "rho_2024", "rho_mean_annual")
    )
    assert {Path(path).name for path in opened} == {"train.csv", "val.csv"}
