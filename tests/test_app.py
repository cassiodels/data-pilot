"""Testes de renderização headless da interface Streamlit (AppTest)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_ENTRYPOINT = Path(__file__).resolve().parent.parent / "main.py"


def test_app_renders_dashboard_and_chat_without_exceptions() -> None:
    at = AppTest.from_file(str(APP_ENTRYPOINT), default_timeout=20)
    at.run()
    assert not at.exception

    # Navega para o menu "Converse com os Dados"
    radio = at.sidebar.radio[0]
    radio.set_value("Converse com os Dados").run()
    assert not at.exception
