"""Юридический агент: риски договора по нормативным документам.

Каркас (задача 8 плана). Контракт: принимает текст договора, требования
пользователя и RAG-окружение, возвращает markdown-отчёт с цитатами
(документ, статья/страница) либо явное «данных нет».
"""

from __future__ import annotations


def analyze(
    contract_text: str,
    requirements: list[str] | None = None,
    *,
    client=None,
    model: str | None = None,
    norms=None,
    embedder=None,
) -> str:
    """Возвращает markdown-отчёт. Пока — заглушка до задачи 8."""
    requirements = requirements or []
    lines = [
        "## Статус",
        "",
        "Анализ ещё не реализован (задача 8 плана).",
    ]
    if requirements:
        lines += ["", "## Учтённые требования пользователя"]
        lines += [f"- {item}" for item in requirements]
    if not contract_text.strip():
        lines += ["", "Договор не передан: анализировать нечего."]
    return "\n".join(lines) + "\n"
