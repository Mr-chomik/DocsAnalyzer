import json
from types import SimpleNamespace

import pytest

from app.confirm import ConfirmationGate
from app.main import run_pipeline
from app.memory import UserMemory
from app.monitoring import (
    BudgetExceededError,
    EventLogger,
    MonitoringCompletions,
    PRICING,
    SessionMonitor,
    estimate_cost,
    model_label,
    model_name,
)
from app.parser import as_client
from app.rag import NormChunk, build_word_overlap_index
from app.workspace import Workspace


def _read_events(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _usage(prompt, completion, cached=0):
    details = SimpleNamespace(cached_tokens=cached) if cached else None
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=details,
    )


def test_model_name_strips_uri():
    assert model_name("gpt://folder/aliceai-llm-flash/latest") == "aliceai-llm-flash"
    assert model_name("gpt://folder/yandexgpt-5.1/latest") == "yandexgpt-5.1"
    assert model_name("yandexgpt-5.1") == "yandexgpt-5.1"


def test_estimate_cost_uses_pricing():
    assert estimate_cost(_usage(1000, 1000), "aliceai-llm-flash") == pytest.approx(
        0.3
    )


def test_estimate_cost_considers_cached_tokens():
    cost = estimate_cost(_usage(1000, 0, cached=500), "aliceai-llm-flash")
    assert cost == pytest.approx(0.0625)


def test_estimate_cost_returns_none_for_unknown_model():
    assert estimate_cost(_usage(1000, 1000), "unknown-model") is None


def test_pricing_matches_ai_studio_tariffs():
    assert PRICING["aliceai-llm-flash"] == {
        "input": 0.1,
        "cached": 0.025,
        "output": 0.2,
    }
    assert PRICING["yandexgpt-5.1"] == {
        "input": 0.8,
        "cached": 0.8,
        "output": 0.8,
    }


def test_pricing_covers_default_models():
    from app.config import (
        FALLBACK_MODEL,
        FAST_MODEL,
        GUARD_MODEL,
        STRONG_MODEL,
    )

    for model in (FAST_MODEL, STRONG_MODEL, GUARD_MODEL, FALLBACK_MODEL):
        assert model_name(model) in PRICING


def test_model_label_is_human_readable():
    assert model_label("gpt://folder/aliceai-llm-flash/latest") == (
        "Alice AI LLM Flash"
    )
    assert model_label("gpt://folder/yandexgpt-5.1/latest") == "YandexGPT Pro 5.1"
    assert model_label("custom-model") == "custom-model"


def test_zero_budget_blocks_new_calls():
    monitor = SessionMonitor(budget_rub=0)
    with pytest.raises(BudgetExceededError):
        monitor.check_budget()


def test_unknown_usage_blocks_new_calls():
    monitor = SessionMonitor()
    monitor.record("yandexgpt-5.1", None, latency_seconds=0.1)
    assert monitor.unknown_usage_calls == 1
    with pytest.raises(BudgetExceededError):
        monitor.check_budget()


def test_monitoring_completions_records_cost():
    class FakeCompletions:
        def create(self, **kwargs):
            message = SimpleNamespace(content="ok", refusal=None, tool_calls=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")],
                usage=_usage(1000, 1000),
            )

    monitor = SessionMonitor()
    wrapped = MonitoringCompletions(FakeCompletions(), monitor)
    wrapped.create(model="gpt://folder/aliceai-llm-flash/latest", messages=[])
    assert monitor.total_cost_rub == pytest.approx(0.3)
    assert len(monitor.log) == 1


def test_event_logger_writes_jsonl_and_sanitizes(tmp_path):
    path = tmp_path / "events.jsonl"
    logger = EventLogger(path)
    logger.log(
        "model_call",
        api_key="super-secret",
        contract_text="секретный текст договора",
        inn="7700000001",
        long_value="x" * 600,
        model="aliceai-llm-flash",
    )
    text = path.read_text(encoding="utf-8")
    assert "super-secret" not in text
    assert "секретный текст договора" not in text
    assert "7700000001" not in text
    records = _read_events(path)
    assert len(records) == 1
    record = records[0]
    assert record["event"] == "model_call"
    assert record["ts"]
    assert record["api_key"] == "[redacted]"
    assert record["contract_text"]["chars"] == len("секретный текст договора")
    assert record["contract_text"]["sha256"]
    assert record["inn"] == "******0001"
    assert record["long_value"]["chars"] == 600
    assert record["model"] == "aliceai-llm-flash"
    assert logger.written == 1
    assert logger.failed == 0


def test_event_logger_does_not_raise_on_write_failure(tmp_path):
    logger = EventLogger(tmp_path)  # путь занят каталогом
    record = logger.log("error", message="boom")
    assert record["event"] == "error"
    assert logger.failed == 1
    assert logger.written == 0


def test_session_monitor_writes_model_call_and_summary(tmp_path):
    path = tmp_path / "events.jsonl"
    monitor = SessionMonitor(logger=EventLogger(path), session_id="dialog-1")
    monitor.record(
        "gpt://folder/yandexgpt-5.1/latest",
        _usage(1000, 1000),
        0.25,
        stage="legal",
        agent="legal",
    )
    monitor.record(
        "unknown-model",
        None,
        0.1,
        stage="summary",
        agent="orchestrator",
        error="RuntimeError: boom",
    )

    summary = monitor.summary()
    assert summary["session"] == "dialog-1"
    assert summary["calls"] == 2
    assert summary["total_tokens"] == 2000
    assert summary["cost_rub"] == pytest.approx(1.6)
    assert summary["errors"] == 1
    assert summary["unknown_usage_calls"] == 0
    assert summary["by_model"]["yandexgpt-5.1"]["cost_rub"] == pytest.approx(
        1.6
    )
    assert summary["by_model"]["unknown-model"]["errors"] == 1

    records = _read_events(path)
    assert [record["event"] for record in records] == [
        "model_call",
        "model_call",
    ]
    assert records[0]["session"] == "dialog-1"
    assert records[0]["stage"] == "legal"
    assert records[0]["status"] == "ok"
    assert records[1]["status"] == "error"
    assert records[1]["error"] == "RuntimeError: boom"


def test_session_monitor_completion_records_success_and_error(tmp_path):
    path = tmp_path / "events.jsonl"
    monitor = SessionMonitor(logger=EventLogger(path), session_id="d1")

    class FakeCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                message = SimpleNamespace(
                    content="ok", refusal=None, tool_calls=None
                )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=message, finish_reason="stop"
                        )
                    ],
                    usage=_usage(100, 50),
                )
            raise RuntimeError("сеть недоступна")

    client = as_client(FakeCompletions())
    monitor.completion(
        "planner",
        client,
        agent="orchestrator",
        model="aliceai-llm-flash",
        messages=[],
    )
    with pytest.raises(RuntimeError):
        monitor.completion(
            "summary",
            client,
            agent="orchestrator",
            model="aliceai-llm-flash",
            messages=[],
        )

    assert [entry.stage for entry in monitor.log] == ["planner", "summary"]
    assert monitor.log[0].prompt_tokens == 100
    assert monitor.log[1].error == "RuntimeError: сеть недоступна"
    assert monitor.errors == 1
    assert monitor.unknown_usage_calls == 0


def test_session_monitor_tool_logs_sanitized_arguments(tmp_path):
    path = tmp_path / "events.jsonl"
    monitor = SessionMonitor(logger=EventLogger(path), session_id="d1")
    result = monitor.tool(
        "check_counterparty",
        lambda: {"found": True, "status": "active"},
        arguments={"inn": "7700000001"},
        agent="finance",
        summarize=lambda payload: {"found": payload["found"]},
    )
    assert result["found"] is True
    record = _read_events(path)[0]
    assert record["event"] == "tool_call"
    assert record["tool"] == "check_counterparty"
    assert record["agent"] == "finance"
    assert record["status"] == "ok"
    assert record["arguments"]["inn"] == "******0001"
    assert record["result"] == {"found": True}

    with pytest.raises(ValueError):
        monitor.tool(
            "broken", lambda: (_ for _ in ()).throw(ValueError("bad"))
        )
    error_record = _read_events(path)[1]
    assert error_record["status"] == "error"
    assert error_record["error"] == "ValueError: bad"


def test_pipeline_writes_full_monitoring_trail(tmp_path):
    class FullCompletions:
        def create(self, **kwargs):
            system = kwargs["messages"][0]["content"]
            if "классификатор безопасности" in system:
                content = (
                    '{"verdict": "safe", "reasoning": "ok", "evidence": ""}'
                )
            elif "оркестратор-планировщик" in system:
                content = json.dumps(
                    {
                        "notes": "Полный анализ.",
                        "tasks": [
                            {
                                "agent": "legal",
                                "model": "strong",
                                "instruction": "Проверить неустойку.",
                            },
                            {
                                "agent": "finance",
                                "model": "strong",
                                "instruction": "Проверить аванс.",
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
            elif "юридический агент" in system:
                content = (
                    "## Юридические риски\n\nРиск неустойки.\n\n"
                    "Источник: ГК РФ, Статья 330. Понятие неустойки"
                )
            elif "финансовый агент" in system:
                content = "## Финансовые риски\n\nРиск 100% аванса."
            else:
                content = "Кратко: есть риски."
            message = SimpleNamespace(
                content=content, refusal=None, tool_calls=None
            )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=message, finish_reason="stop")
                ],
                usage=_usage(100, 50),
            )

    def lookup(inn):
        return {
            "found": True,
            "inn": inn,
            "name": "ООО «Ромашка»",
            "status": "active",
            "bankruptcy": False,
            "sanctions": [],
            "risk_level": "low",
        }

    chunks = [
        NormChunk(
            "gk#0",
            "ГК РФ",
            "Статья 330. Понятие неустойки",
            None,
            "## Статья 330. Понятие неустойки\n\n"
            "Неустойкой признаётся штраф, пени за просрочку исполнения.",
        )
    ]
    path = tmp_path / "events.jsonl"
    monitor = SessionMonitor(
        logger=EventLogger(path), session_id="dialog-mon"
    )
    workspace = Workspace("dialog-mon", root=tmp_path / "workspace")

    result = run_pipeline(
        "dialog-mon",
        "Проверь договор",
        "Договор поставки. Неустойка 0,5% в день. Оплата авансом 100%. "
        "Поставщик: ООО «Ромашка», ИНН 7700000001.",
        client=as_client(FullCompletions()),
        memory=UserMemory(tmp_path / "user.json"),
        workspace=workspace,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
        counterparty_lookup=lookup,
        monitor=monitor,
    )

    assert result.status == "ok"
    assert result.metrics["calls"] >= 2
    assert result.metrics["total_tokens"] > 0
    records = _read_events(path)
    events = [record["event"] for record in records]

    assert "pipeline_started" in events
    assert "plan_created" in events
    assert "session_summary" in events
    assert "report_written" in events
    assert {"agent_started", "agent_finished"} <= set(events)
    assert {"planner", "legal", "finance", "summary"} <= {
        record["stage"]
        for record in records
        if record["event"] == "model_call"
    }
    assert {"rag_search", "check_counterparty"} <= {
        record["tool"]
        for record in records
        if record["event"] == "tool_call"
    }
    safety_sources = {
        record["source"]
        for record in records
        if record["event"] == "safety_verdict"
    }
    assert {"user_message", "contract", "tool_output", "agent_report"} <= (
        safety_sources
    )

    text = path.read_text(encoding="utf-8")
    assert "ИНН 7700000001" not in text
    assert "Риск 100% аванса" not in text
    started = next(
        record for record in records if record["event"] == "pipeline_started"
    )
    assert started["contract_text"]["chars"] > 0
    assert started["contract_text"]["sha256"]
    summary = next(
        record for record in records if record["event"] == "session_summary"
    )
    assert summary["session"] == "dialog-mon"
    assert summary["calls"] == result.metrics["calls"]


def test_confirmation_gate_logs_decisions_without_payload_values(tmp_path):
    path = tmp_path / "events.jsonl"
    monitor = SessionMonitor(logger=EventLogger(path), session_id="d1")
    gate = ConfirmationGate(monitor)
    action = gate.request(
        "memory_write", {"requirement": "секретное требование"}
    )
    gate.approve(action.id)
    rejected = gate.request(
        "memory_write", {"requirement": "другое секретное требование"}
    )
    gate.reject(rejected.id, reason="передумал")

    records = _read_events(path)
    assert [record["decision"] for record in records] == [
        "requested",
        "approved",
        "requested",
        "rejected",
    ]
    assert records[0]["payload_keys"] == ["requirement"]
    assert records[3]["reason"] == "передумал"
    text = path.read_text(encoding="utf-8")
    assert "секретное требование" not in text
    assert "другое секретное требование" not in text
