"""Оркестратор: план задач, выбор модели и агрегация отчёта.

План строится по запросу, тексту договора и требованиям пользователя: темы
определяют инструкции агентам, а ``routing.choose_model`` — уровень модели
(fast/strong). Это не статический список задач: для короткого запроса без
договора план может выбрать fast, для анализа договора — strong.
"""

from __future__ import annotations

import re

from app.config import FAST_MODEL, STRONG_MODEL
from app.rag import build_queries
from app.routing import choose_model

_INN_RE = re.compile(r"ИНН\s*:?\s*(?:\d{10}|\d{12})", re.IGNORECASE)
_FINANCE_RE = re.compile(
    r"оплат|цена|стоимост|предоплат|аванс|плат[её]ж|расч[её]т|штраф|неустойк|"
    r"пен[ия]|бюджет|валют|убыт|контрагент|банкрот|санкц|инн|финанс",
    re.IGNORECASE,
)
_LEGAL_RE = re.compile(
    r"прав|юридическ|закон|договор|обязательств|ответственност|расторж|"
    r"суд|иск|поставк|подряд|услуг|аренд|купл|продаж",
    re.IGNORECASE,
)


def _model_level(*texts: str) -> str:
    text = "\n".join(item for item in texts if item)
    return "strong" if choose_model(text) == STRONG_MODEL else "fast"


def resolve_model(level: str | None) -> str:
    """Преобразует уровень из плана в URI модели Yandex."""
    return FAST_MODEL if (level or "").lower() == "fast" else STRONG_MODEL


def _topics(text: str) -> list[str]:
    return build_queries(text, max_queries=6)


def build_plan(
    query: str,
    contract_text: str = "",
    requirements: list[str] | None = None,
) -> dict:
    """Строит план анализа по запросу, договору и требованиям пользователя.

    Задачи всегда покрывают оба профильных анализа (юридический и финансовый),
    потому что пайплайн обязан вернуть оба раздела отчёта. Меняются инструкции
    (темы, найденные в договоре), упоминание проверки контрагента и уровень
    модели. Уровень выбирает ``routing.choose_model`` по сложности входных
    данных, а не константа.
    """
    query = (query or "").strip()
    contract_text = contract_text or ""
    requirements = requirements or []
    analysis_text = "\n".join([query, contract_text, *requirements]).strip()
    topics = _topics(analysis_text)
    topic_text = ", ".join(topics) if topics else "общие условия договора"
    has_inn = bool(_INN_RE.search(contract_text))
    level = _model_level(query, contract_text, *requirements)

    legal_instruction = (
        f"Проверить юридические риски по темам: {topic_text}; "
        "подкрепить выводы нормами и проверить требования пользователя."
    )
    finance_instruction = (
        f"Проверить финансовые риски по темам: {topic_text}; "
        + (
            "проверить контрагента по ИНН через MCP."
            if has_inn
            else "проверить порядок расчётов и ответственность за убытки."
        )
    )
    if requirements:
        legal_instruction += " Учесть требования пользователя."
        finance_instruction += " Учесть требования пользователя."

    notes = f"Запрос: {query or 'без запроса'}."
    if topics:
        notes += " Темы: " + ", ".join(topics) + "."
    domains = []
    if _LEGAL_RE.search(analysis_text):
        domains.append("юридический")
    if _FINANCE_RE.search(analysis_text):
        domains.append("финансовый")
    if domains:
        notes += " Домены: " + ", ".join(domains) + "."
    notes += f" Выбранный уровень модели: {level}."

    return {
        "notes": notes,
        "tasks": [
            {
                "agent": "legal",
                "model": level,
                "instruction": legal_instruction,
            },
            {
                "agent": "finance",
                "model": level,
                "instruction": finance_instruction,
            },
        ],
        "topics": topics,
        "model": level,
    }


def plan_to_markdown(plan: dict) -> str:
    lines = ["# План анализа", ""]
    if plan.get("notes"):
        lines += [plan["notes"], ""]
    lines.append("## Задачи")
    for task in plan.get("tasks", []):
        lines.append(f"- {task['agent']} ({task['model']}): {task['instruction']}")
    return "\n".join(lines).rstrip() + "\n"


def _split_sources(text: str) -> tuple[str, str]:
    """Отделяет блок «Источники», чтобы поставить его в конец итогового отчёта."""
    marker = "\n## Источники"
    if marker in text:
        body, sources = text.split(marker, 1)
        return body.rstrip(), ("## Источники" + sources).strip()
    if text.startswith("## Источники"):
        return "", text.strip()
    return text.rstrip(), ""


def aggregate_reports(
    query: str,
    legal: str,
    finance: str,
    safety_notes: list[str] | None = None,
) -> str:
    """Собирает отчёты агентов в итоговый документ."""
    legal_body, legal_sources = _split_sources(legal.strip())
    parts = [
        "# Отчёт о рисках",
        "",
        f"Запрос: {query.strip()}",
        "",
        "## Юридические риски",
        "",
        legal_body,
        "",
        "## Финансовые риски",
        "",
        finance.strip(),
    ]
    if safety_notes:
        parts += ["", "## Безопасность", ""] + [f"- {note}" for note in safety_notes]
    if legal_sources:
        parts += ["", legal_sources]
    return "\n".join(parts).rstrip() + "\n"
