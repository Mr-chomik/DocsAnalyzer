"""Общие утилиты для работы с ответами чат-моделей."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Protocol


class _Completions(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class _Chat(Protocol):
    completions: _Completions


class ChatClient(Protocol):
    chat: _Chat


def as_client(completions: Any) -> Any:
    """Оборачивает объект completions в клиент с интерфейсом chat.completions."""
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def read_field(source: Any, name: str, default: Any = None) -> Any:
    """Читает поле из dict или объекта; None трактуется как отсутствие значения."""
    if isinstance(source, dict):
        value = source.get(name, default)
    else:
        value = getattr(source, name, default)
    return default if value is None else value


def checked_message(response, *, allow_tools: bool = False):
    """Проверяет, что ответ модели завершён и согласован."""
    choices = read_field(response, "choices")
    if not choices:
        raise ValueError("API не вернул choices")
    choice = choices[0]
    message = read_field(choice, "message")
    reason = read_field(choice, "finish_reason")
    if reason not in ({"stop", "tool_calls"} if allow_tools else {"stop"}):
        raise ValueError(f"Незавершённый ответ: {reason}")
    if read_field(message, "refusal"):
        raise ValueError("Модель отказалась отвечать")
    calls = read_field(message, "tool_calls") or []
    if calls:
        if not allow_tools or reason != "tool_calls":
            raise ValueError("Несогласованный ответ с tool_calls")
    elif not read_field(message, "content") or reason != "stop":
        raise ValueError("В ответе нет завершённого текста")
    return message
