"""Финансовый агент: финансовые риски и проверка контрагента.

Каркас (задача 9 плана). Контракт: текст договора + MCP-инструмент
check_counterparty для проверки контрагента по ИНН, markdown-отчёт на выходе.
"""

from __future__ import annotations


def analyze(
    contract_text: str,
    *,
    client=None,
    model: str | None = None,
    counterparty_inn: str | None = None,
    counterparty_lookup=None,
) -> str:
    """Возвращает markdown-отчёт. Пока — заглушка до задачи 9."""
    lines = ["## Статус", "", "Анализ ещё не реализован (задача 9 плана)."]
    if counterparty_inn:
        lines += ["", f"Контрагент по ИНН `{counterparty_inn}` будет проверен через MCP."]
    if not contract_text.strip():
        lines += ["", "Договор не передан: анализировать нечего."]
    return "\n".join(lines) + "\n"
