import pytest


@pytest.fixture(autouse=True)
def _isolated_event_log(tmp_path, monkeypatch):
    """Тесты не должны писать в рабочий logs/events.jsonl."""
    monkeypatch.setenv(
        "DOCS_ANALYZER_LOG_PATH", str(tmp_path / "events.jsonl")
    )
