"""Общий бюджет сессии: шаги инструментов, токены и стоимость.

Бюджет создаётся один раз на запуск пайплайна и разделяется между агентами.
Он не даёт одному длинному диалогу бесконечно вызывать MCP/RAG и модели:
шаги инструментов ограничены ``MAX_TOOL_STEPS``, а расход моделей — лимитом
токенов и бюджетом в рублях.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from app.config import MAX_SESSION_TOKENS, MAX_TOOL_STEPS, SESSION_BUDGET_RUB
from app.monitoring import BudgetExceededError, estimate_cost
from app.parser import as_client, read_field


@dataclass
class SessionBudget:
    """Потокобезопасный счётчик шагов и расхода моделей на одну сессию."""

    max_steps: int = MAX_TOOL_STEPS
    max_tokens: int = MAX_SESSION_TOKENS
    max_cost_rub: float | None = SESSION_BUDGET_RUB
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_rub: float = 0.0
    exhausted: bool = False
    steps_exhausted: bool = False
    reason: str = ""
    step_names: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def _refresh_locked(self) -> None:
        if self.total_tokens > self.max_tokens:
            self.exhausted = True
            self.reason = (
                f"Превышен лимит токенов сессии ({self.max_tokens}); "
                f"израсходовано {self.total_tokens}."
            )
        elif self.max_cost_rub is not None and self.cost_rub > self.max_cost_rub:
            self.exhausted = True
            self.reason = (
                f"Превышен бюджет сессии ({self.max_cost_rub:g} ₽); "
                f"израсходовано {self.cost_rub:.2f} ₽."
            )

    def check(self) -> None:
        """Блокирует новый вызов модели, если бюджет уже исчерпан."""
        with self._lock:
            self._refresh_locked()
            if self.exhausted:
                raise BudgetExceededError(self.reason)

    def take_step(self, name: str = "tool") -> None:
        """Учитывает шаг инструмента; при превышении лимита поднимает ошибку.

        Лимит шагов останавливает только инструменты (RAG/MCP), но не вызовы
        модели: агент может сформировать отчёт по уже собранным данным.
        """
        with self._lock:
            self._refresh_locked()
            if self.exhausted:
                raise BudgetExceededError(self.reason)
            if self.steps >= self.max_steps:
                self.steps_exhausted = True
                self.reason = (
                    f"Достигнут лимит шагов инструментов ({self.max_steps})."
                )
                raise BudgetExceededError(self.reason)
            self.steps += 1
            self.step_names.append(name)

    def record_usage(self, model: str, usage) -> None:
        """Добавляет расход одного вызова; не рвёт уже полученный ответ."""
        prompt = read_field(usage, "prompt_tokens")
        completion = read_field(usage, "completion_tokens")
        if prompt is None and completion is None:
            return
        try:
            cost = estimate_cost(usage, model)
        except (TypeError, ValueError):
            cost = None
        with self._lock:
            self.prompt_tokens += int(prompt or 0)
            self.completion_tokens += int(completion or 0)
            if cost is not None:
                self.cost_rub += cost
            self._refresh_locked()


class BudgetedCompletions:
    """Оборачивает completions и списывает расход с общего бюджета сессии."""

    def __init__(self, inner_completions, budget: SessionBudget):
        self._inner = inner_completions
        self._budget = budget

    def create(self, **kwargs):
        self._budget.check()
        response = self._inner.create(**kwargs)
        self._budget.record_usage(
            str(kwargs.get("model", "unknown")), read_field(response, "usage")
        )
        return response


def with_budget(client, budget: SessionBudget):
    """Возвращает клиент с учётом бюджета; None остаётся None."""
    if client is None:
        return None
    completions = client.chat.completions
    if isinstance(completions, BudgetedCompletions):
        return client
    return as_client(BudgetedCompletions(completions, budget))
