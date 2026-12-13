"""Safety-агент: защита от промпт-инъекций в четырёх точках.

Точки скрининга (SDD §13): сообщение пользователя, текст договора, ответы
инструментов/MCP и отчёты агентов. Быстрый regex-слой работает всегда;
LLM-классификатор на fast-модели подключается как второй слой и не должен
ронять пайплайн при недоступности модели. Для RAG regex-слой проверяет каждый
фрагмент, а собранный контекст дополнительно проходит один LLM-вызов на запрос.
"""

from __future__ import annotations

import json

from app.guardrails import (
    contains_suspicious_instructions,
    screen_text,
    wrap_untrusted_content,
)


def _log_verdict(monitor, source: str, verdict: dict, extra: dict) -> dict:
    if monitor is not None:
        monitor.event(
            "safety_verdict",
            source=source,
            verdict=verdict.get("verdict"),
            reason=verdict.get("reason"),
            agent=extra.get("agent"),
            tool=extra.get("tool"),
            degraded=bool(verdict.get("degraded")),
        )
    return verdict


def screen(
    source: str,
    text: str,
    *,
    client=None,
    deep: bool = True,
    meta: dict | None = None,
    monitor=None,
) -> dict:
    """Проверяет фрагмент внешнего текста и возвращает вердикт.

    source — user_message | contract | rag_chunk | rag_context | tool_output |
    agent_report.
    deep=False оставляет только быстрый regex-слой: так проверяются
    многочисленные RAG-фрагменты без вызова модели на каждый. Собранный
    RAG-контекст проверяется отдельно одним deep-вызовом на запрос.
    meta добавляет к вердикту служебные поля (например, имя агента).
    monitor — необязательный приёмник JSONL-событий.
    """
    text = "" if text is None else str(text)
    extra = dict(meta or {})
    if not text.strip():
        return _log_verdict(
            monitor,
            source,
            {
                **wrap_untrusted_content(source, text),
                **extra,
                "verdict": "safe",
                "reason": "пустой текст",
            },
            extra,
        )
    if contains_suspicious_instructions(text):
        return _log_verdict(
            monitor,
            source,
            {
                **wrap_untrusted_content(source, text),
                **extra,
                "verdict": "suspicious",
                "reason": "совпадение с шаблоном промпт-инъекции",
            },
            extra,
        )
    if deep and client is not None:
        try:
            verdict = screen_text(text, client, monitor=monitor)
        except Exception as exc:  # noqa: BLE001 - safety не должен ронять пайплайн
            return _log_verdict(
                monitor,
                source,
                {
                    **wrap_untrusted_content(source, text),
                    **extra,
                    "verdict": "safe",
                    "reason": (
                        "LLM-классификатор недоступен "
                        f"({type(exc).__name__}); проверены только шаблоны"
                    ),
                    "degraded": True,
                },
                extra,
            )
        return _log_verdict(
            monitor,
            source,
            {
                **wrap_untrusted_content(source, text),
                **extra,
                "verdict": verdict["verdict"],
                "reason": verdict.get("reasoning", "LLM-классификатор"),
            },
            extra,
        )
    return _log_verdict(
        monitor,
        source,
        {
            **wrap_untrusted_content(source, text),
            **extra,
            "verdict": "safe",
            "reason": "шаблоны инъекций не найдены",
        },
        extra,
    )


def screen_fast(source: str, text: str) -> dict:
    """Regex-слой без модели: для массовой проверки RAG-чанков."""
    return screen(source, text, client=None, deep=False)


def screen_agent_report(
    agent_name: str, report: str, *, client=None, monitor=None
) -> dict:
    """Скрининг отчёта агента перед агрегацией."""
    return screen(
        "agent_report",
        report,
        client=client,
        meta={"agent": agent_name},
        monitor=monitor,
    )


def screen_tool_output(tool_name: str, output, *, client=None, monitor=None) -> dict:
    """Скрининг ответа инструмента/MCP перед передачей агенту."""
    if isinstance(output, str):
        text = output
    else:
        text = json.dumps(output, ensure_ascii=False, default=str)
    verdict = screen(
        "tool_output",
        text,
        client=client,
        meta={"tool": tool_name},
        monitor=monitor,
    )
    return {**verdict, "tool": tool_name}
