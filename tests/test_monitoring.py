from types import SimpleNamespace

import pytest

from app.monitoring import (
    BudgetExceededError,
    MonitoringCompletions,
    SessionMonitor,
    estimate_cost,
    model_name,
)


def _usage(prompt, completion, cached=0):
    details = SimpleNamespace(cached_tokens=cached) if cached else None
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=details,
    )


def test_model_name_strips_uri():
    assert model_name("gpt://folder/qwen3.6-35b-a3b/latest") == "qwen3.6-35b-a3b"
    assert model_name("qwen3-235b-a22b-fp8") == "qwen3-235b-a22b-fp8"


def test_estimate_cost_uses_pricing():
    assert estimate_cost(_usage(1000, 1000), "qwen3.6-35b-a3b") == pytest.approx(0.5)


def test_estimate_cost_considers_cached_tokens():
    cost = estimate_cost(_usage(1000, 0, cached=500), "qwen3.6-35b-a3b")
    assert cost == pytest.approx(0.125)


def test_estimate_cost_returns_none_for_unknown_model():
    assert estimate_cost(_usage(1000, 1000), "unknown-model") is None


def test_zero_budget_blocks_new_calls():
    monitor = SessionMonitor(budget_rub=0)
    with pytest.raises(BudgetExceededError):
        monitor.check_budget()


def test_unknown_usage_blocks_new_calls():
    monitor = SessionMonitor()
    monitor.record("qwen3.6-35b-a3b", None, latency_seconds=0.1)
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
    wrapped.create(model="gpt://folder/qwen3.6-35b-a3b/latest", messages=[])
    assert monitor.total_cost_rub == pytest.approx(0.5)
    assert len(monitor.log) == 1
