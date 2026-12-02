import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from app.mcp_server import check_counterparty, load_counterparties, mcp


@pytest.fixture
async def client_session():
    async with create_connected_server_and_client_session(
        mcp._mcp_server, raise_exceptions=True
    ) as session:
        yield session


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_list_tools_returns_counterparty_tool(client_session):
    result = await client_session.list_tools()
    assert {tool.name for tool in result.tools} == {"check_counterparty"}


@pytest.mark.anyio
async def test_known_counterparty_returns_card(client_session):
    result = await client_session.call_tool(
        "check_counterparty", {"inn": "7700000001"}
    )
    assert result.isError is not True
    payload = json.loads(result.content[0].text)
    assert payload["found"] is True
    assert payload["risk_level"] == "low"


@pytest.mark.anyio
async def test_unknown_counterparty_is_not_invented(client_session):
    result = await client_session.call_tool(
        "check_counterparty", {"inn": "7700000009"}
    )
    payload = json.loads(result.content[0].text)
    assert payload["found"] is False


@pytest.mark.anyio
async def test_invalid_inn_returns_tool_error(client_session):
    result = await client_session.call_tool("check_counterparty", {"inn": "abc"})
    assert result.isError is True


def test_load_counterparties_from_custom_path(tmp_path):
    path = tmp_path / "companies.json"
    path.write_text(
        json.dumps({"companies": [{"inn": "7700000005", "name": "Тест"}]}),
        encoding="utf-8",
    )
    assert load_counterparties(path)["7700000005"]["name"] == "Тест"


def test_check_counterparty_rejects_short_inn():
    with pytest.raises(ValueError):
        check_counterparty("123")
