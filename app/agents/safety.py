"""Safety-агент: защита от промпт-инъекций.

Каркас (задача 6 плана): сейчас regex-слой и опциональный LLM-классификатор.
Полная четырехточечная схема и исследование атак — задача 6/15.
"""

from __future__ import annotations

from app.guardrails import (
    contains_suspicious_instructions,
    screen_text,
    wrap_untrusted_content,
)


def screen(source: str, text: str, *, client=None) -> dict:
    """Проверяет фрагмент внешнего текста и возвращает вердикт.

    source — user_message | contract | tool_output | agent_report.
    """
    if contains_suspicious_instructions(text):
        return {
            **wrap_untrusted_content(source, text),
            "verdict": "suspicious",
            "reason": "совпадение с шаблоном промпт-инъекции",
        }
    if client is not None:
        verdict = screen_text(text, client)
        return {
            **wrap_untrusted_content(source, text),
            "verdict": verdict["verdict"],
            "reason": verdict.get("reasoning", "LLM-классификатор"),
        }
    return {
        **wrap_untrusted_content(source, text),
        "verdict": "safe",
        "reason": "шаблоны инъекций не найдены",
    }
