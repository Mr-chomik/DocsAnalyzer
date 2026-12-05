"""Safety-агент: защита от промпт-инъекций в четырёх точках.

Точки скрининга (SDD §13): сообщение пользователя, текст договора, ответы
инструментов/MCP и отчёты агентов. Быстрый regex-слой работает всегда;
LLM-классификатор на fast-модели подключается как второй слой и не должен
ронять пайплайн при недоступности модели.
"""

from __future__ import annotations

import json

from app.guardrails import (
    contains_suspicious_instructions,
    screen_text,
    wrap_untrusted_content,
)


def screen(
    source: str,
    text: str,
    *,
    client=None,
    deep: bool = True,
    meta: dict | None = None,
) -> dict:
    """Проверяет фрагмент внешнего текста и возвращает вердикт.

    source — user_message | contract | rag_chunk | tool_output | agent_report.
    deep=False оставляет только быстрый regex-слой: так проверяются
    многочисленные RAG-фрагменты без вызова модели на каждый.
    meta добавляет к вердикту служебные поля (например, имя агента).
    """
    text = "" if text is None else str(text)
    extra = dict(meta or {})
    if not text.strip():
        return {
            **wrap_untrusted_content(source, text),
            **extra,
            "verdict": "safe",
            "reason": "пустой текст",
        }
    if contains_suspicious_instructions(text):
        return {
            **wrap_untrusted_content(source, text),
            **extra,
            "verdict": "suspicious",
            "reason": "совпадение с шаблоном промпт-инъекции",
        }
    if deep and client is not None:
        try:
            verdict = screen_text(text, client)
        except Exception as exc:  # noqa: BLE001 - safety не должен ронять пайплайн
            return {
                **wrap_untrusted_content(source, text),
                **extra,
                "verdict": "safe",
                "reason": (
                    "LLM-классификатор недоступен "
                    f"({type(exc).__name__}); проверены только шаблоны"
                ),
                "degraded": True,
            }
        return {
            **wrap_untrusted_content(source, text),
            **extra,
            "verdict": verdict["verdict"],
            "reason": verdict.get("reasoning", "LLM-классификатор"),
        }
    return {
        **wrap_untrusted_content(source, text),
        **extra,
        "verdict": "safe",
        "reason": "шаблоны инъекций не найдены",
    }


def screen_fast(source: str, text: str) -> dict:
    """Regex-слой без модели: для массовой проверки RAG-чанков."""
    return screen(source, text, client=None, deep=False)


def screen_agent_report(agent_name: str, report: str, *, client=None) -> dict:
    """Скрининг отчёта агента перед агрегацией."""
    return screen(
        "agent_report",
        report,
        client=client,
        meta={"agent": agent_name},
    )


def screen_tool_output(tool_name: str, output, *, client=None) -> dict:
    """Скрининг ответа инструмента/MCP перед передачей агенту."""
    if isinstance(output, str):
        text = output
    else:
        text = json.dumps(output, ensure_ascii=False, default=str)
    verdict = screen("tool_output", text, client=client)
    return {**verdict, "tool": tool_name}
