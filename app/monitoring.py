"""Мониторинг: JSONL-логи, учёт токенов, стоимости и ошибок.

Контур observability (SDD §16):
- ``EventLogger`` пишет события в ``logs/events.jsonl`` (по строке на событие);
- ``SessionMonitor`` считает расход одной сессии и пишет ``model_call``,
  ``tool_call``, ``safety_verdict`` и другие события;
- полный текст договора/сообщений в логи не попадает: только длина и хэш,
  секреты и аргументы инструментов санитизируются.

Логирование не должно ронять пайплайн: ошибки записи файла только считаются.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.cache import cached_tokens
from app.parser import read_field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
EVENTS_PATH = LOGS_DIR / "events.jsonl"

MAX_LOG_TEXT = 500
MAX_ERROR_CHARS = 300

# Тарифы Yandex AI Studio, синхронный режим: ₽ за 1000 токенов с НДС.
# Источник — прайс «Цены в рублях» в AI Studio, сверено 2026-12-12.
# Учитываем только модели, которые использует проект: если переопределить имя
# в .env на модель вне списка, её расход будет помечен как неизвестный.
# Цена токенов инструментов в прайсе отличается от входных и в estimate_cost
# не участвует: вызовы функций учитываются отдельной ставкой.
PRICING = {
    "aliceai-llm-flash": {"input": 0.1, "cached": 0.025, "output": 0.2},
    "yandexgpt-5.1": {"input": 0.8, "cached": 0.8, "output": 0.8},
}
PRICING_DATE = "2026-12-12"

# Человекочитаемые названия моделей: в интерфейсе показываем их, а короткий
# идентификатор оставляем в подсказке, чтобы модель можно было переопределить.
MODEL_LABELS = {
    "aliceai-llm-flash": "Alice AI LLM Flash",
    "yandexgpt-5.1": "YandexGPT Pro 5.1",
}

# Ключи, значения которых нельзя писать в лог даже частично.
_SECRET_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "cookie",
    "credential",
    "credentials",
    "password",
    "passwd",
    "secret",
    "token",
    "access_token",
    "refresh_token",
}
# Текстовые поля: вместо содержимого пишем длину и короткий SHA-256.
_TEXT_KEYS = {
    "query",
    "text",
    "contract",
    "contract_text",
    "report",
    "report_text",
    "prompt",
    "content",
    "instruction",
}
_INN_RE = re.compile(r"^\d{10}$|^\d{12}$")


class BudgetExceededError(RuntimeError):
    pass


class LoggingError(RuntimeError):
    """Ошибка записи JSONL-лога (не прерывает основной сценарий)."""


def model_name(model):
    """Вытаскивает короткое имя модели из URI вида gpt://folder/model/latest."""
    return model.rstrip("/").removesuffix("/latest").removesuffix("/rc").split("/")[-1]


def model_label(model) -> str:
    """Человекочитаемое название модели для интерфейса."""
    name = model_name(model)
    return MODEL_LABELS.get(name, name)


def estimate_cost(usage, model):
    """Оценивает стоимость вызова в рублях; None, если тариф или usage неизвестны."""
    rates = PRICING.get(model_name(model))
    prompt, output = (
        read_field(usage, "prompt_tokens"),
        read_field(usage, "completion_tokens"),
    )
    if rates is None or prompt is None or output is None:
        return None
    cached = cached_tokens(usage)
    if not 0 <= cached <= prompt or output < 0:
        raise ValueError("Неверные счётчики usage")
    return (
        (prompt - cached) * rates["input"]
        + cached * rates["cached"]
        + output * rates["output"]
    ) / 1000


def events_path() -> Path:
    """Путь JSONL-лога: ``DOCS_ANALYZER_LOG_PATH`` или ``logs/events.jsonl``."""
    raw = os.getenv("DOCS_ANALYZER_LOG_PATH", "").strip()
    return Path(raw) if raw else EVENTS_PATH


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def text_fingerprint(text: str | None) -> dict:
    """Безопасное представление текста: длина и короткий хэш, без содержимого."""
    value = "" if text is None else str(text)
    return {"chars": len(value), "sha256": _sha256(value)}


def _mask_inn(value: str) -> str:
    if _INN_RE.match(value):
        return "*" * (len(value) - 4) + value[-4:]
    return "[masked]"


def _sanitize(key: str, value: Any) -> Any:
    key_lower = (key or "").lower().replace("-", "_")
    if key_lower in _SECRET_KEYS:
        return "[redacted]"
    if isinstance(value, dict):
        return {str(k): _sanitize(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(key, item) for item in value]
    if isinstance(value, str):
        if key_lower == "inn":
            return _mask_inn(value)
        if key_lower in _TEXT_KEYS or len(value) > MAX_LOG_TEXT:
            return text_fingerprint(value)
        return value[:MAX_LOG_TEXT]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:MAX_LOG_TEXT]


def _format_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:MAX_ERROR_CHARS]}"


class EventLogger:
    """Потокобезопасный JSONL-логгер; ошибки записи не прерывают пайплайн."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else events_path()
        self._lock = threading.Lock()
        self.written = 0
        self.failed = 0

    def log(self, event: str, **fields) -> dict:
        record = {"ts": _now_iso(), "event": str(event)}
        record.update(
            {str(name): _sanitize(str(name), value) for name, value in fields.items()}
        )
        line = json.dumps(record, ensure_ascii=False, default=str)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                self.written += 1
        except OSError:
            # Мониторинг — вспомогательный контур: диск/права не должны
            # блокировать анализ договора.
            self.failed += 1
        return record


@dataclass
class UsageEntry:
    model: str
    latency_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    cost_rub: float | None
    stage: str = "model"
    agent: str | None = None
    error: str | None = None


@dataclass
class SessionMonitor:
    """Счётчик расхода и источник событий одной сессии."""

    budget_rub: float | None = None
    logger: EventLogger | None = None
    session_id: str | None = None
    log: list[UsageEntry] = field(default_factory=list)
    errors: int = 0
    started_at: float = field(default_factory=time.monotonic)
    started_iso: str = field(default_factory=_now_iso)

    @property
    def total_cost_rub(self):
        return sum(e.cost_rub for e in self.log if e.cost_rub is not None)

    @property
    def total_tokens(self) -> int:
        return sum(
            (e.prompt_tokens or 0) + (e.completion_tokens or 0) for e in self.log
        )

    @property
    def unknown_usage_calls(self):
        # Ошибка вызова модели — отдельное событие; она не должна навсегда
        # блокировать следующие вызовы как «неизвестный расход».
        return sum(
            e.cost_rub is None and e.error is None for e in self.log
        )

    def check_budget(self):
        if self.unknown_usage_calls or (
            self.budget_rub is not None and self.total_cost_rub >= self.budget_rub
        ):
            raise BudgetExceededError(
                "Расход неизвестен или достигнут бюджет; проверьте отчёт перед новой сессией"
            )

    def event(self, event: str, **fields) -> None:
        if self.session_id:
            fields.setdefault("session", self.session_id)
        if self.logger is not None:
            self.logger.log(event, **fields)

    def record(
        self,
        model,
        usage,
        latency_seconds,
        *,
        stage: str = "model",
        agent: str | None = None,
        error: str | None = None,
    ) -> UsageEntry:
        entry = UsageEntry(
            model=model,
            latency_seconds=latency_seconds,
            prompt_tokens=read_field(usage, "prompt_tokens"),
            completion_tokens=read_field(usage, "completion_tokens"),
            cached_tokens=cached_tokens(usage) if usage else None,
            cost_rub=estimate_cost(usage, model),
            stage=stage,
            agent=agent,
            error=error,
        )
        self.log.append(entry)
        if error:
            self.errors += 1
        self.event(
            "model_call",
            stage=stage,
            agent=agent,
            model=model_name(str(model)),
            status="error" if error else "ok",
            latency_ms=round(latency_seconds * 1000, 1),
            prompt_tokens=entry.prompt_tokens,
            completion_tokens=entry.completion_tokens,
            cached_tokens=entry.cached_tokens,
            cost_rub=entry.cost_rub,
            error=error,
        )
        return entry

    def completion(self, stage: str, client, *, agent: str | None = None, **kwargs):
        """Вызывает модель и записывает расход/ошибку в лог и сводку.

        Жёсткие лимиты сессии остаются за ``SessionBudget``; собственный
        ``budget_rub`` проверяется, только если он явно задан.
        """
        if self.budget_rub is not None:
            self.check_budget()
        model = kwargs.get("model", "unknown")
        start = time.monotonic()
        try:
            response = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - ошибка логируется и пробрасывается
            self.record(
                model,
                None,
                time.monotonic() - start,
                stage=stage,
                agent=agent,
                error=_format_error(exc),
            )
            raise
        self.record(
            model,
            read_field(response, "usage"),
            time.monotonic() - start,
            stage=stage,
            agent=agent,
        )
        return response

    def tool(
        self,
        name: str,
        action: Callable[[], Any],
        *,
        arguments: dict | None = None,
        agent: str | None = None,
        summarize: Callable[[Any], dict] | None = None,
    ):
        """Вызывает инструмент и логирует имя, аргументы (санитизированные), время."""
        start = time.monotonic()
        try:
            result = action()
        except Exception as exc:  # noqa: BLE001 - ошибка логируется и пробрасывается
            self.event(
                "tool_call",
                tool=name,
                agent=agent,
                status="error",
                latency_ms=round((time.monotonic() - start) * 1000, 1),
                arguments=arguments or {},
                error=_format_error(exc),
            )
            raise
        summary: dict = {}
        if summarize is not None:
            try:
                summary = summarize(result) or {}
            except Exception:  # noqa: BLE001 - сводка не должна ломать вызов
                summary = {}
        self.event(
            "tool_call",
            tool=name,
            agent=agent,
            status="ok",
            latency_ms=round((time.monotonic() - start) * 1000, 1),
            arguments=arguments or {},
            result=summary,
        )
        return result

    def summary(self) -> dict:
        by_model: dict[str, dict] = {}
        for entry in self.log:
            name = model_name(str(entry.model))
            bucket = by_model.setdefault(
                name,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "cost_rub": 0.0,
                    "unknown_usage_calls": 0,
                    "errors": 0,
                },
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += entry.prompt_tokens or 0
            bucket["completion_tokens"] += entry.completion_tokens or 0
            bucket["cached_tokens"] += entry.cached_tokens or 0
            if entry.cost_rub is None:
                bucket["unknown_usage_calls"] += 1
            else:
                bucket["cost_rub"] += entry.cost_rub
            if entry.error:
                bucket["errors"] += 1
        for bucket in by_model.values():
            bucket["cost_rub"] = round(bucket["cost_rub"], 4)
        return {
            "session": self.session_id,
            "started_at": self.started_iso,
            "elapsed_seconds": round(time.monotonic() - self.started_at, 1),
            "calls": len(self.log),
            "prompt_tokens": sum(e.prompt_tokens or 0 for e in self.log),
            "completion_tokens": sum(e.completion_tokens or 0 for e in self.log),
            "cached_tokens": sum(e.cached_tokens or 0 for e in self.log),
            "total_tokens": self.total_tokens,
            "cost_rub": round(self.total_cost_rub, 4),
            "unknown_usage_calls": self.unknown_usage_calls,
            "errors": self.errors,
            "by_model": by_model,
        }


class MonitoringCompletions:
    """Оборачивает completions и записывает расход в SessionMonitor."""

    def __init__(
        self,
        inner_completions,
        monitor,
        *,
        stage: str = "model",
        agent: str | None = None,
    ):
        self._inner, self._monitor = inner_completions, monitor
        self._stage = stage
        self._agent = agent

    def create(self, **kwargs):
        self._monitor.check_budget()
        model = kwargs.get("model", "unknown")
        start = time.monotonic()
        try:
            response = self._inner.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - запись ошибки и проброс
            self._monitor.record(
                model,
                None,
                time.monotonic() - start,
                stage=self._stage,
                agent=self._agent,
                error=_format_error(exc),
            )
            raise
        self._monitor.record(
            model,
            read_field(response, "usage"),
            time.monotonic() - start,
            stage=self._stage,
            agent=self._agent,
        )
        return response


def create_completion(client, monitor, *, stage: str, agent: str | None = None, **kwargs):
    """Вызов модели через монитор; без монитора — обычный вызов клиента."""
    if monitor is None:
        return client.chat.completions.create(**kwargs)
    return monitor.completion(stage, client, agent=agent, **kwargs)


def call_tool(
    monitor,
    name: str,
    action: Callable[[], Any],
    *,
    arguments: dict | None = None,
    agent: str | None = None,
    summarize: Callable[[Any], dict] | None = None,
):
    """Вызов инструмента через монитор; без монитора — прямой вызов."""
    if monitor is None:
        return action()
    return monitor.tool(
        name,
        action,
        arguments=arguments,
        agent=agent,
        summarize=summarize,
    )
