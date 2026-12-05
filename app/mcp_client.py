"""Синхронный клиент к собственному MCP-серверу DocsAnalyzer.

Запускает ``app.mcp_server`` отдельным процессом по stdio, вызывает инструмент
и возвращает его JSON-ответ. Пайплайн вызывает этот клиент из финансового
агента; при ошибке агент не падает, а сообщает, что проверка не выполнена.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TIMEOUT_SECONDS = 30


async def _call_tool_async(tool_name: str, arguments: dict) -> dict:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            text = result.content[0].text if result.content else ""
            if result.isError:
                raise RuntimeError(text or f"Инструмент {tool_name} вернул ошибку")
            return json.loads(text) if text else {}


def call_tool(
    tool_name: str,
    arguments: dict,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict:
    """Вызывает MCP-инструмент синхронно с таймаутом."""
    return asyncio.run(
        asyncio.wait_for(_call_tool_async(tool_name, arguments), timeout=timeout)
    )


def lookup_counterparty(inn: str) -> dict:
    """Проверяет контрагента через MCP-инструмент check_counterparty."""
    payload = call_tool("check_counterparty", {"inn": inn})
    if not isinstance(payload, dict):
        raise RuntimeError("MCP вернул неожиданный формат ответа")
    return payload
