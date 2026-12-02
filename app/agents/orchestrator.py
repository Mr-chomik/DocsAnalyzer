"""Оркестратор: план задач, выбор модели и агрегация отчёта.

Каркас (задача 7 плана): план пока детерминированный. LLM-планирование
с выбором fast/strong подключается при реализации агента.
"""

from __future__ import annotations

DEFAULT_TASKS = (
    {
        "agent": "legal",
        "model": "strong",
        "instruction": "Проверить юридические риски договора по нормативным документам",
    },
    {
        "agent": "finance",
        "model": "strong",
        "instruction": "Проверить финансовые условия и контрагента",
    },
)


def build_plan(query: str) -> dict:
    """Возвращает план анализа: список задач и модель для каждой."""
    return {
        "notes": f"Запрос: {query.strip()}",
        "tasks": [dict(task) for task in DEFAULT_TASKS],
    }


def plan_to_markdown(plan: dict) -> str:
    lines = ["# План анализа", ""]
    if plan.get("notes"):
        lines += [plan["notes"], ""]
    lines.append("## Задачи")
    for task in plan.get("tasks", []):
        lines.append(f"- {task['agent']} ({task['model']}): {task['instruction']}")
    return "\n".join(lines).rstrip() + "\n"


def aggregate_reports(
    query: str,
    legal: str,
    finance: str,
    safety_notes: list[str] | None = None,
) -> str:
    """Собирает отчёты агентов в итоговый документ."""
    parts = [
        "# Отчёт о рисках",
        "",
        f"Запрос: {query.strip()}",
        "",
        "## Юридические риски",
        "",
        legal.strip(),
        "",
        "## Финансовые риски",
        "",
        finance.strip(),
    ]
    if safety_notes:
        parts += ["", "## Безопасность", ""] + [f"- {note}" for note in safety_notes]
    return "\n".join(parts).rstrip() + "\n"
