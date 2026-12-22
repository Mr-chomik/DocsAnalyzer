"""Ядро пайплайна: агенты, обмен через workspace, память и гейт подтверждений.

Схема шага (SDD §8): safety(вход) -> план -> legal/finance параллельно ->
safety(отчёты) -> агрегация и запись report.md.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field

from app import mcp_client
from app.agents import financial, legal, orchestrator, safety
from app.budget import SessionBudget, with_budget
from app.config import MAX_CONTRACT_CHARS
from app.memory import UserMemory
from app.monitoring import (
    BudgetExceededError,
    EventLogger,
    SessionMonitor,
    model_name,
)
from app.workspace import (
    DOC_FINANCE,
    DOC_LEGAL,
    DOC_PLAN,
    DOC_REPORT,
    DOC_SAFETY,
    Workspace,
)

DEFAULT_TIMEOUT_SECONDS = 120.0


@dataclass
class PipelineResult:
    status: str
    report: str = ""
    plan: dict | None = None
    safety: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def _task_model(plan: dict | None, agent: str) -> str:
    for task in (plan or {}).get("tasks", []):
        if task.get("agent") == agent:
            return orchestrator.resolve_model(task.get("model"))
    return orchestrator.resolve_model("strong")


def _task_instruction(plan: dict | None, agent: str) -> str | None:
    for task in (plan or {}).get("tasks", []):
        if task.get("agent") == agent:
            return task.get("instruction")
    return None


def _contract_limit_note(contract_text: str) -> str | None:
    """Предупреждение, если договор длиннее лимита и агенты увидят не весь текст."""
    if len(contract_text) <= MAX_CONTRACT_CHARS:
        return None
    limit = f"{MAX_CONTRACT_CHARS:,}".replace(",", " ")
    return (
        f"Договор длиннее {limit} символов: агенты анализируют только первые "
        f"{limit}; условия в конце документа не проверялись."
    )


def _run_agents(
    contract_text: str,
    requirements: list[str],
    *,
    client,
    timeout_seconds: float,
    norms=None,
    embedder=None,
    rag_screener=None,
    rag_context_screener=None,
    counterparty_lookup=None,
    tool_screener=None,
    on_tool_verdict=None,
    plan: dict | None = None,
    budget: SessionBudget | None = None,
    monitor: SessionMonitor | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    results: dict[str, str] = {}
    errors: dict[str, str] = {}
    agents = orchestrator.planned_agents(plan)
    submitted: dict[str, float] = {}
    pool = ThreadPoolExecutor(max_workers=max(1, len(agents)))
    try:
        futures = {}
        for name in agents:
            instruction = _task_instruction(plan, name)
            submitted[name] = time.monotonic()
            if monitor is not None:
                monitor.event(
                    "agent_started",
                    agent=name,
                    model=model_name(_task_model(plan, name)),
                )
            if name == "legal":
                futures[name] = pool.submit(
                    legal.analyze,
                    contract_text,
                    requirements,
                    client=client,
                    model=_task_model(plan, "legal"),
                    norms=norms,
                    embedder=embedder,
                    screener=rag_screener,
                    context_screener=rag_context_screener,
                    budget=budget,
                    instruction=instruction,
                    monitor=monitor,
                )
            else:
                futures[name] = pool.submit(
                    financial.analyze,
                    contract_text,
                    requirements,
                    client=client,
                    model=_task_model(plan, "finance"),
                    counterparty_lookup=counterparty_lookup,
                    tool_screener=tool_screener,
                    on_tool_verdict=on_tool_verdict,
                    budget=budget,
                    instruction=instruction,
                    monitor=monitor,
                )
        # Один общий дедлайн на весь запуск: n агентов не могут растянуть
        # ожидание до n * timeout_seconds.
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        for name, future in futures.items():
            remaining = max(0.0, deadline - time.monotonic())
            try:
                results[name] = future.result(timeout=remaining)
                if monitor is not None:
                    monitor.event(
                        "agent_finished",
                        agent=name,
                        status="ok",
                        latency_ms=round(
                            (time.monotonic() - submitted[name]) * 1000, 1
                        ),
                        result_chars=len(results[name]),
                    )
            except FuturesTimeout:
                future.cancel()
                errors[name] = "Агент не ответил за отведённое время."
                if monitor is not None:
                    monitor.event(
                        "agent_finished",
                        agent=name,
                        status="timeout",
                        latency_ms=round(
                            (time.monotonic() - submitted[name]) * 1000, 1
                        ),
                        error=errors[name],
                    )
            except BudgetExceededError as exc:
                errors[name] = f"Бюджет сессии исчерпан: {exc}"
                if monitor is not None:
                    monitor.event(
                        "agent_finished",
                        agent=name,
                        status="budget_exceeded",
                        latency_ms=round(
                            (time.monotonic() - submitted[name]) * 1000, 1
                        ),
                        error=errors[name],
                    )
            except Exception as exc:  # noqa: BLE001 - агент не должен ронять пайплайн
                errors[name] = f"Агент завершился с ошибкой: {exc}"
                if monitor is not None:
                    monitor.event(
                        "agent_finished",
                        agent=name,
                        status="error",
                        latency_ms=round(
                            (time.monotonic() - submitted[name]) * 1000, 1
                        ),
                        error=errors[name],
                    )
    finally:
        # Зависший агент не должен держать поток запроса дольше лимита:
        # не ждём завершения рабочих потоков, а только отменяем ещё не
        # запущенные задачи. Уже выполняющийся HTTP-вызов доживает в фоне,
        # но его результат игнорируется.
        pool.shutdown(wait=False, cancel_futures=True)
    return results, errors


def _safety_markdown(verdicts: list[dict]) -> str:
    lines = ["# Вердикты safety-агента", ""]
    for verdict in verdicts:
        source = verdict["source"]
        if verdict.get("agent"):
            source = f"{source} ({verdict['agent']})"
        elif verdict.get("tool"):
            source = f"{source} ({verdict['tool']})"
        lines.append(
            f"- {source}: **{verdict['verdict']}** — {verdict['reason']}"
        )
    return "\n".join(lines).rstrip() + "\n"


def _wrap_doc(title: str, body: str) -> str:
    return f"# {title}\n\n{body.strip()}\n"


def _session_metrics(monitor: SessionMonitor) -> dict:
    metrics = monitor.summary()
    monitor.event("session_summary", **metrics)
    return metrics


def run_pipeline(
    dialog_id: str,
    query: str,
    contract_text: str = "",
    *,
    client=None,
    memory: UserMemory | None = None,
    workspace: Workspace | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    norms=None,
    embedder=None,
    counterparty_lookup=None,
    budget: SessionBudget | None = None,
    monitor: SessionMonitor | None = None,
) -> PipelineResult:
    """Основной путь пользователя: запрос + договор -> отчёт о рисках."""
    workspace = workspace or Workspace(dialog_id)
    memory = memory or UserMemory()
    if counterparty_lookup is None:
        counterparty_lookup = mcp_client.lookup_counterparty
    budget = budget or SessionBudget()
    monitor = monitor or SessionMonitor(
        session_id=dialog_id, logger=EventLogger()
    )
    client = with_budget(client, budget)

    monitor.event(
        "pipeline_started",
        dialog_id=dialog_id,
        query=query,
        contract_text=contract_text,
        has_client=client is not None,
    )

    verdicts: list[dict] = []
    for source, text in (("user_message", query), ("contract", contract_text)):
        verdict = safety.screen(source, text, client=client, monitor=monitor)
        verdicts.append(verdict)
        if verdict["verdict"] != "safe":
            workspace.write(DOC_SAFETY, _safety_markdown(verdicts))
            label = "Запрос" if source == "user_message" else "Текст договора"
            monitor.event(
                "pipeline_blocked",
                stage="input_safety",
                source=source,
                reason=verdict["reason"],
            )
            return PipelineResult(
                status="blocked",
                safety=verdicts,
                notes=[
                    f"{label} содержит признаки промпт-инъекции и отклонён.",
                    f"Причина: {verdict['reason']}",
                ],
                metrics=_session_metrics(monitor),
            )

    profile = memory.load()
    requirements = profile.get("contract_requirements", [])
    monitor.event("requirements_loaded", count=len(requirements))
    plan = orchestrator.build_plan(
        query,
        contract_text,
        requirements,
        client=client,
        monitor=monitor,
    )
    planned = orchestrator.planned_agents(plan)
    skipped = [agent for agent in orchestrator.AGENT_ORDER if agent not in planned]
    monitor.event(
        "plan_created",
        source=plan.get("source"),
        model=plan.get("model"),
        fallback_reason=plan.get("fallback_reason"),
        tasks=[
            {"agent": task.get("agent"), "model": task.get("model")}
            for task in plan.get("tasks", [])
        ],
        topics=plan.get("topics", []),
    )
    workspace.write(DOC_PLAN, orchestrator.plan_to_markdown(plan))

    tool_verdicts: list[dict] = []

    def tool_screener(tool_name: str, payload) -> dict:
        return safety.screen_tool_output(
            tool_name, payload, client=client, monitor=monitor
        )

    def rag_context_screener(text: str) -> dict:
        # Один LLM-скрининг уже собранного RAG-контекста на запрос.
        # Поштучная проверка найденных фрагментов остаётся дешёвым regex-слоем.
        return safety.screen(
            "rag_context", text, client=client, monitor=monitor
        )

    results, errors = _run_agents(
        contract_text,
        requirements,
        client=client,
        timeout_seconds=timeout_seconds,
        norms=norms,
        embedder=embedder,
        rag_screener=safety.screen_fast,
        rag_context_screener=rag_context_screener,
        counterparty_lookup=counterparty_lookup,
        tool_screener=tool_screener,
        on_tool_verdict=tool_verdicts.append,
        plan=plan,
        budget=budget,
        monitor=monitor,
    )
    verdicts.extend(tool_verdicts)
    tool_rejected = any(
        verdict.get("source") == "tool_output" and verdict["verdict"] != "safe"
        for verdict in tool_verdicts
    )

    report_verdicts: dict[str, dict] = {}
    for name in planned:
        verdict = safety.screen_agent_report(
            name,
            results.get(name) or errors.get(name, ""),
            client=client,
            monitor=monitor,
        )
        verdicts.append(verdict)
        report_verdicts[name] = verdict

    rejected = [
        name
        for name, verdict in report_verdicts.items()
        if verdict["verdict"] != "safe"
    ]
    if len(rejected) == len(report_verdicts):
        workspace.write(DOC_SAFETY, _safety_markdown(verdicts))
        monitor.event(
            "pipeline_blocked",
            stage="report_safety",
            agents=rejected,
        )
        return PipelineResult(
            status="blocked",
            safety=verdicts,
            notes=[
                "Отчёты агентов отклонены safety-агентом: найдены признаки "
                "промпт-инъекции."
            ],
            metrics=_session_metrics(monitor),
        )

    for name in rejected:
        results[name] = (
            "## Статус\n\n"
            f"Отчёт `{name}` отклонён safety-агентом "
            f"({report_verdicts[name]['reason']}); содержимое не используется."
        )

    def planned_text(name: str) -> str:
        if name not in planned:
            return ""
        return results.get(name) or errors.get(
            name, "Агент не вернул результат."
        )

    legal_text = planned_text("legal")
    finance_text = planned_text("finance")

    for name, doc, title in (
        ("legal", DOC_LEGAL, "Юридический анализ"),
        ("finance", DOC_FINANCE, "Финансовый анализ"),
    ):
        body = planned_text(name)
        if not body:
            body = (
                "## Статус\n\n"
                "Раздел не выполнялся: "
                f"{orchestrator.AGENT_LABELS[name]} не входит в план анализа."
            )
        workspace.write(doc, _wrap_doc(title, body))
    workspace.write(DOC_SAFETY, _safety_markdown(verdicts))
    monitor.event(
        "workspace_written",
        documents=[DOC_PLAN, DOC_LEGAL, DOC_FINANCE, DOC_SAFETY],
    )

    notes: list[str] = []
    limit_note = _contract_limit_note(contract_text)
    if limit_note:
        notes.append(limit_note)
    if any(verdict["verdict"] != "safe" for verdict in verdicts):
        notes.append("Часть входных данных помечена safety-агентом как подозрительная.")
    if any(verdict.get("degraded") for verdict in verdicts):
        notes.append(
            "LLM-классификатор safety недоступен; проверены только шаблоны инъекций."
        )
    if rejected:
        notes.append(
            "Отчёты, помеченные safety-агентом как подозрительные, исключены из итога."
        )
    if tool_rejected:
        notes.append(
            "Ответ MCP помечен safety-агентом как подозрительный и не использован."
        )
    if errors:
        notes.append("Часть агентов завершилась с ошибкой; отчёт неполный.")
    if skipped:
        notes.append(
            "План не включает: "
            + ", ".join(orchestrator.AGENT_LABELS[agent] for agent in skipped)
            + "."
        )
    if budget.exhausted:
        notes.append(f"Бюджет сессии исчерпан: {budget.reason}")
    elif budget.steps_exhausted or budget.steps >= budget.max_steps:
        notes.append(
            f"Использован лимит шагов инструментов ({budget.max_steps}); "
            "дальнейшие проверки остановлены."
        )

    report = orchestrator.aggregate_reports(
        query,
        legal_text,
        finance_text,
        safety_notes=notes or None,
        requirements=requirements,
        client=client,
        plan=plan,
        screener=safety.screen_fast,
        monitor=monitor,
    )
    workspace.write(DOC_REPORT, report)

    status = (
        "partial"
        if errors
        or rejected
        or tool_rejected
        or budget.exhausted
        or budget.steps_exhausted
        else "ok"
    )
    monitor.event(
        "report_written",
        status=status,
        report=report,
        notes=notes,
        skipped=skipped,
        errors=list(errors),
    )
    metrics = _session_metrics(monitor)
    return PipelineResult(
        status=status,
        report=report,
        plan=plan,
        safety=verdicts,
        notes=notes,
        metrics=metrics,
    )
