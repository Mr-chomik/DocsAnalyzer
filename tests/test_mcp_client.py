import pytest

from app import mcp_client


def test_lookup_counterparty_calls_mcp_tool(monkeypatch):
    captured = {}

    def fake_call_tool(tool_name, arguments, *, timeout=30):
        captured["tool"] = tool_name
        captured["arguments"] = arguments
        return {"found": True, "inn": arguments["inn"]}

    monkeypatch.setattr(mcp_client, "call_tool", fake_call_tool)
    payload = mcp_client.lookup_counterparty("7700000001")
    assert captured == {
        "tool": "check_counterparty",
        "arguments": {"inn": "7700000001"},
    }
    assert payload["found"] is True


def test_lookup_counterparty_rejects_bad_payload(monkeypatch):
    monkeypatch.setattr(
        mcp_client, "call_tool", lambda *args, **kwargs: ["not", "a", "dict"]
    )
    with pytest.raises(RuntimeError):
        mcp_client.lookup_counterparty("7700000001")
