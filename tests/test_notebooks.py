"""Verifica que los cuadernos documentales estén ejecutados y sin errores."""

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_NAMES = [
    "00_indice_crispml.ipynb",
    "01_comprension_datos_eda.ipynb",
    "02_preparacion_sin_fuga.ipynb",
    "03_modelado_validacion.ipynb",
    "04_evaluacion_prueba.ipynb",
    "05_explicabilidad_errores.ipynb",
    "06_despliegue_monitoreo.ipynb",
]


def test_notebooks_exist_and_are_executed():
    for name in NOTEBOOK_NAMES:
        path = ROOT / "notebooks" / name
        assert path.exists(), f"Falta {name}"
        assert path.stat().st_size < 10 * 1024 * 1024, f"{name} supera 10 MB"
        notebook = nbformat.read(path, as_version=4)
        code_cells = [
            cell for cell in notebook.cells if cell.cell_type == "code"
        ]
        assert code_cells, f"{name} no tiene celdas de código"
        assert all(
            cell.get("execution_count") is not None
            and cell.get("outputs") is not None
            for cell in code_cells
        ), f"{name} tiene una celda sin ejecutar"
        assert all(
            output.output_type != "error"
            for cell in code_cells
            for output in cell.get("outputs", [])
        ), f"{name} contiene una salida de error"
