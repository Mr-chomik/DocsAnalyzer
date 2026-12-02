"""Собственный MCP-сервер: проверка контрагента по локальному каталогу.

Каталог data/counterparties.json — учебная имитация внешнего сервиса
(ТЗ допускает локальный каталог). Инструмент вызывается финансовым агентом.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from mcp.server.fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COUNTERPARTIES_PATH = PROJECT_ROOT / "data" / "counterparties.json"

INN_RE = re.compile(r"^\d{10}(\d{2})?$")

mcp = FastMCP("docsanalyzer")


def load_counterparties(path: Path = COUNTERPARTIES_PATH) -> dict[str, dict]:
    """Загружает каталог и индексирует его по ИНН."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise ValueError("Каталог контрагентов повреждён") from exc
    companies = payload.get("companies", [])
    if not isinstance(companies, list):
        raise ValueError("Неверный формат каталога контрагентов")
    return {company["inn"]: company for company in companies}


@mcp.tool()
def check_counterparty(inn: str) -> dict:
    """Проверяет контрагента по ИНН в локальном каталоге.

    Args:
        inn: ИНН организации (10 цифр) или ИП (12 цифр).
    """
    if not isinstance(inn, str) or not INN_RE.fullmatch(inn.strip()):
        raise ValueError("ИНН должен состоять из 10 или 12 цифр")
    company = load_counterparties().get(inn.strip())
    if company is None:
        return {
            "found": False,
            "inn": inn.strip(),
            "message": "Контрагент не найден в каталоге",
        }
    return {"found": True, **company, "source": "локальный каталог-имитация"}


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
