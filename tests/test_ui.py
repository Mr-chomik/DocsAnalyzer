from pathlib import Path

from streamlit.testing.v1 import AppTest

UI_PATH = Path(__file__).resolve().parent.parent / "app" / "ui.py"


def test_ui_runs_without_exceptions():
    app = AppTest.from_file(str(UI_PATH))
    app.run(timeout=10)
    assert len(app.exception) == 0


def test_ui_renders_title():
    app = AppTest.from_file(str(UI_PATH))
    app.run(timeout=10)
    assert app.title[0].value.startswith("DocsAnalyzer")
