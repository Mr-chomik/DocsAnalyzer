"""Фоновые задачи пайплайна для веб-интерфейса.

Пайплайн синхронный и может идти десятки секунд, поэтому веб-слой запускает
его в отдельном потоке и отдаёт HTMX-фрагменты статуса. Логика пайплайна
не меняется: здесь только запуск, наблюдение и сбор событий мониторинга.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.main import PipelineResult, run_pipeline
from app.monitoring import EventLogger, SessionMonitor
from app.web.result_cache import ResultCache


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class Job:
    """Один запуск пайплайна: статус, события и результат."""

    id: str
    dialog_id: str
    query: str
    contract_names: list[str] = field(default_factory=list)
    extraction_notes: list[str] = field(default_factory=list)
    status: str = "queued"
    created_at: str = field(default_factory=_now_iso)
    started_at: float | None = None
    finished_at: float | None = None
    events: list[dict] = field(default_factory=list)
    result: PipelineResult | None = None
    error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_event(self, record: dict) -> None:
        with self._lock:
            self.events.append(record)

    def snapshot_events(self) -> list[dict]:
        with self._lock:
            return list(self.events)

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at or time.monotonic()
        return round(end - self.started_at, 1)


class _JobLogger:
    """Пишет событие и в JSONL, и в память задачи для живого прогресса."""

    def __init__(self, job: Job, file_logger: EventLogger):
        self._job = job
        self._file = file_logger

    def log(self, event: str, **fields) -> dict:
        record = self._file.log(event, **fields)
        self._job.add_event(record)
        return record


class JobManager:
    """Потокобезопасный менеджер фоновых запусков пайплайна."""

    def __init__(
        self,
        runner: Callable[..., PipelineResult] = run_pipeline,
        *,
        log_path: Path | str | None = None,
        cache: ResultCache | None = None,
    ):
        self._runner = runner
        self._log_path = log_path
        self._cache = cache
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    @property
    def cache(self) -> ResultCache | None:
        return self._cache

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def active_for(self, dialog_id: str) -> bool:
        with self._lock:
            return any(
                job.dialog_id == dialog_id
                and job.status in {"queued", "running"}
                for job in self._jobs.values()
            )

    def active_job_for(self, dialog_id: str) -> Job | None:
        """Последняя незавершённая задача диалога (для восстановления статуса)."""
        with self._lock:
            active = [
                job
                for job in self._jobs.values()
                if job.dialog_id == dialog_id
                and job.status in {"queued", "running"}
            ]
        return active[-1] if active else None

    def start(
        self,
        dialog_id: str,
        query: str,
        contract_text: str = "",
        *,
        contract_names: list[str] | None = None,
        extraction_notes: list[str] | None = None,
        on_complete: Callable[[Job], None] | None = None,
        cache_key: str | None = None,
        **kwargs: Any,
    ) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            dialog_id=dialog_id,
            query=query,
            contract_names=list(contract_names or []),
            extraction_notes=list(extraction_notes or []),
        )
        with self._lock:
            self._jobs[job.id] = job
        thread = threading.Thread(
            target=self._run,
            args=(job, contract_text, kwargs, on_complete, cache_key),
            name=f"pipeline-{job.id}",
            daemon=True,
        )
        thread.start()
        return job

    def _run(
        self,
        job: Job,
        contract_text: str,
        kwargs: dict,
        on_complete: Callable[[Job], None] | None,
        cache_key: str | None = None,
    ) -> None:
        job.status = "running"
        job.started_at = time.monotonic()
        monitor = SessionMonitor(
            session_id=job.dialog_id,
            logger=_JobLogger(job, EventLogger(self._log_path)),
        )
        try:
            cached = (
                self._cache.get(cache_key)
                if self._cache is not None and cache_key
                else None
            )
            if cached is not None:
                self._cache.restore(job.dialog_id, cached)
                job.result = _cached_result(cached.result)
                _replay_cached_events(monitor, job.result)
                _notify(on_complete, job)
                job.status = "done"
                return
            job.result = self._runner(
                job.dialog_id,
                job.query,
                contract_text,
                monitor=monitor,
                **kwargs,
            )
            if (
                self._cache is not None
                and cache_key
                and job.result is not None
                and job.result.status == "ok"
                and job.result.report
            ):
                self._cache.put(cache_key, job.result, job.dialog_id)
            _notify(on_complete, job)
            job.status = "done"
        except Exception as exc:  # noqa: BLE001 - ошибка показывается в интерфейсе
            job.error = f"{type(exc).__name__}: {exc}"
            _notify(on_complete, job)
            job.status = "error"
        finally:
            job.finished_at = time.monotonic()


def _cached_result(result: PipelineResult) -> PipelineResult:
    """Копия результата с нулевым расходом: модели при кэш-хите не вызывались."""
    metrics = dict(getattr(result, "metrics", {}) or {})
    saved_cost = metrics.get("cost_rub", 0)
    saved_tokens = metrics.get("total_tokens", 0)
    metrics.update(
        {
            "cost_rub": 0,
            "total_tokens": 0,
            "calls": 0,
            "by_model": {},
            "elapsed_seconds": 0.0,
            "cache_hit": True,
            "saved_cost_rub": saved_cost,
            "saved_tokens": saved_tokens,
        }
    )
    notes = list(getattr(result, "notes", []) or [])
    notes.append(
        "Повторный запрос: отчёт взят из кэша, модельные вызовы не выполнялись."
    )
    return replace(result, metrics=metrics, notes=notes)


def _replay_cached_events(monitor: SessionMonitor, result: PipelineResult) -> None:
    """Восстанавливает таймлайн задачи по сохранённому результату."""
    monitor.event("cache_hit", kind="pipeline")
    for verdict in getattr(result, "safety", []) or []:
        if verdict.get("source") in {"user_message", "contract"}:
            monitor.event(
                "safety_verdict",
                source=verdict.get("source"),
                verdict=verdict.get("verdict"),
                reason=verdict.get("reason"),
            )
    plan = getattr(result, "plan", None) or {}
    if plan:
        monitor.event(
            "plan_created",
            source=plan.get("source"),
            model=plan.get("model"),
            tasks=plan.get("tasks", []),
            topics=plan.get("topics", []),
        )
        for task in plan.get("tasks", []):
            agent = task.get("agent")
            if agent:
                monitor.event(
                    "agent_finished", agent=agent, status="ok", latency_ms=0
                )
    monitor.event(
        "report_written",
        status=getattr(result, "status", "ok"),
        report=getattr(result, "report", ""),
        notes=getattr(result, "notes", []),
    )


def _notify(callback: Callable[[Job], None] | None, job: Job) -> None:
    if callback is None:
        return
    try:
        callback(job)
    except Exception:  # noqa: BLE001 - сбой UI-колбэка не ломает задачу
        pass
