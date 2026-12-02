from types import SimpleNamespace

import pytest

from app.parser import as_client, checked_message, read_field


def _response(content="ok", reason="stop", refusal=None, tool_calls=None):
    message = SimpleNamespace(content=content, refusal=refusal, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=reason)]
    )


def test_read_field_supports_dict_and_object():
    assert read_field({"a": 1}, "a") == 1
    assert read_field(SimpleNamespace(a=2), "a") == 2
    assert read_field({}, "a", "default") == "default"
    assert read_field({"a": None}, "a", "default") == "default"


def test_checked_message_accepts_complete_answer():
    assert checked_message(_response("готово")).content == "готово"


def test_checked_message_rejects_truncated_answer():
    with pytest.raises(ValueError, match="Незавершённый"):
        checked_message(_response("...", reason="length"))


def test_checked_message_rejects_refusal():
    with pytest.raises(ValueError, match="отказалась"):
        checked_message(_response("нет", refusal="no"))


def test_checked_message_rejects_empty_content():
    with pytest.raises(ValueError):
        checked_message(_response(""))


def test_checked_message_allows_tool_calls():
    calls = [SimpleNamespace(id="1")]
    message = checked_message(
        _response(None, reason="tool_calls", tool_calls=calls), allow_tools=True
    )
    assert message.tool_calls == calls


def test_as_client_exposes_completions():
    completions = object()
    assert as_client(completions).chat.completions is completions
