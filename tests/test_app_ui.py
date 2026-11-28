"""Pruebas de interfaz del prototipo con Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_app_starts_without_exceptions():
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=20).run()
    assert not app.exception


def test_app_renders_all_tabs():
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=20).run()
    assert not app.exception
    tab_names = [tab.label for tab in app.tabs]
    assert tab_names == [
        "Inicio",
        "Pronóstico",
        "Escenario",
        "Sobre el modelo",
        "Errores y límites",
        "Datos y créditos",
    ]


def test_example_buttons_load_the_origin_date_for_each_case():
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=20).run()
    assert not app.exception
    expected_dates = {
        "example_rebote": "2026-06-15",
        "example_domingo": "2025-01-04",
        "example_mejora": "2026-04-07",
    }
    for key, expected_date in expected_dates.items():
        app.button(key=key).click().run()
        assert not app.exception
        selected = app.selectbox(key="selected_date")
        assert selected.value == expected_date


def test_threshold_banner_is_present():
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=20).run()
    assert not app.exception
    warning_text = " ".join(
        warning.value
        for warning in app.warning
        if getattr(warning, "value", "")
    )
    assert "Criterio del 10 % no alcanzado" in warning_text
    assert "no es asesoría financiera" in warning_text
