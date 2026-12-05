"""Ядро пайплайна: агенты, обмен через workspace, память и гейт подтверждений.

Схема шага (SDD §8): safety(вход) -> план -> legal/finance параллельно ->
safety(отчёты) -> агрегация и запись report.md.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field

from app.agents import financial, legal, orchestrator, safety
from app.memory import UserMemory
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


def _run_agents(
    contract_text: str,
    requirements: list[str],
    *,
    client,
    timeout_seconds: float,
    norms=None,
    embedder=None,
    screener=None,
) -> tuple[dict[str, str], dict[str, str]]:
    results: dict[str, str] = {}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            "legal": pool.submit(
                legal.analyze,
                contract_text,
                requirements,
                client=client,
                norms=norms,
                embedder=embedder,
                screener=screener,
            ),
            "finance": pool.submit(
                financial.analyze, contract_text, client=client
            ),
        }
        for name, future in futures.items():
            try:
                results[name] = future.result(timeout=timeout_seconds)
            except FuturesTimeout:
                errors[name] = "Агент не ответил за отведённое время."
            except Exception as exc:  # noqa: BLE001 - агент не должен ронять пайплайн
                errors[name] = f"Агент завершился с ошибкой: {exc}"
    return results, errors


def _safety_markdown(verdicts: list[dict]) -> str:
    lines = ["# Вердикты safety-агента", ""]
    for verdict in verdicts:
        source = verdict["source"]
        if verdict.get("agent"):
            source = f"{source} ({verdict['agent']})"
        lines.append(
            f"- {source}: **{verdict['verdict']}** — {verdict['reason']}"
        )
    return "\n".join(lines).rstrip() + "\n"


def _wrap_doc(title: str, body: str) -> str:
    return f"# {title}\n\n{body.strip()}\n"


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
) -> PipelineResult:
    """Основной путь пользователя: запрос + договор -> отчёт о рисках."""
    workspace = workspace or Workspace(dialog_id)
    memory = memory or UserMemory()

    verdicts: list[dict] = []
    for source, text in (("user_message", query), ("contract", contract_text)):
        verdict = safety.screen(source, text, client=client)
        verdicts.append(verdict)
        if verdict["verdict"] != "safe":
            workspace.write(DOC_SAFETY, _safety_markdown(verdicts))
            label = "Запрос" if source == "user_message" else "Текст договора"
            return PipelineResult(
                status="blocked",
                safety=verdicts,
                notes=[
                    f"{label} содержит признаки промпт-инъекции и отклонён.",
                    f"Причина: {verdict['reason']}",
                ],
            )

    plan = orchestrator.build_plan(query)
    workspace.write(DOC_PLAN, orchestrator.plan_to_markdown(plan))

    profile = memory.load()
    results, errors = _run_agents(
        contract_text,
        profile.get("contract_requirements", []),
        client=client,
        timeout_seconds=timeout_seconds,
        norms=norms,
        embedder=embedder,
        screener=safety.screen_fast,
    )

    report_verdicts: dict[str, dict] = {}
    for name in ("legal", "finance"):
        verdict = safety.screen_agent_report(
            name,
            results.get(name) or errors.get(name, ""),
            client=client,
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
        return PipelineResult(
            status="blocked",
            safety=verdicts,
            notes=[
                "Отчёты агентов отклонены safety-агентом: найдены признаки "
                "промпт-инъекции."
            ],
        )

    for name in rejected:
        results[name] = (
            "## Статус\n\n"
            f"Отчёт `{name}` отклонён safety-агентом "
            f"({report_verdicts[name]['reason']}); содержимое не используется."
        )

    legal_text = results.get("legal") or errors.get("legal", "Агент не вернул результат.")
    finance_text = results.get("finance") or errors.get(
        "finance", "Агент не вернул результат."
    )

    workspace.write(DOC_LEGAL, _wrap_doc("Юридический анализ", legal_text))
    workspace.write(DOC_FINANCE, _wrap_doc("Финансовый анализ", finance_text))
    workspace.write(DOC_SAFETY, _safety_markdown(verdicts))

    notes: list[str] = []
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
    if errors:
        notes.append("Часть агентов завершилась с ошибкой; отчёт неполный.")

    report = orchestrator.aggregate_reports(
        query, legal_text, finance_text, safety_notes=notes or None
    )
    workspace.write(DOC_REPORT, report)

    return PipelineResult(
        status="partial" if errors or rejected else "ok",
        report=report,
        plan=plan,
        safety=verdicts,
        notes=notes,
    )
