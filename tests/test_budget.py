from types import SimpleNamespace

import pytest

from app.budget import BudgetedCompletions, SessionBudget, with_budget
from app.monitoring import BudgetExceededError


def _usage(prompt, completion, cached=0):
    details = SimpleNamespace(cached_tokens=cached) if cached else None
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        prompt_tokens_details=details,
    )


def test_take_step_stops_at_limit():
    budget = SessionBudget(max_steps=2, max_tokens=10_000, max_cost_rub=None)
    budget.take_step("rag_search")
    budget.take_step("mcp:check_counterparty")
    assert budget.steps == 2
    assert budget.step_names == ["rag_search", "mcp:check_counterparty"]

    with pytest.raises(BudgetExceededError) as exc:
        budget.take_step("mcp:check_counterparty")
    assert "лимит шагов" in str(exc.value)
    assert budget.steps_exhausted is True
    assert budget.exhausted is False
    budget.check()  # лимит шагов не запрещает вызовы модели


def test_token_limit_blocks_new_model_calls():
    budget = SessionBudget(max_steps=10, max_tokens=100, max_cost_rub=None)
    budget.record_usage("unknown-model", _usage(60, 60))
    assert budget.total_tokens == 120
    assert budget.exhausted is True
    with pytest.raises(BudgetExceededError) as exc:
        budget.check()
    assert "лимит токенов" in str(exc.value)


def test_cost_limit_blocks_new_model_calls():
    budget = SessionBudget(max_steps=10, max_tokens=10_000, max_cost_rub=0.01)
    budget.record_usage("qwen3.6-35b-a3b", _usage(1000, 1000))
    assert budget.cost_rub == pytest.approx(0.5)
    with pytest.raises(BudgetExceededError) as exc:
        budget.check()
    assert "бюджет сессии" in str(exc.value).lower()


def test_unknown_usage_does_not_block_budget():
    budget = SessionBudget(max_steps=10, max_tokens=100, max_cost_rub=None)
    budget.record_usage("unknown-model", None)
    budget.check()
    assert budget.total_tokens == 0


def test_budgeted_completions_records_usage_and_blocks_next_call():
    class FakeCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(usage=_usage(60, 60))

    inner = FakeCompletions()
    budget = SessionBudget(max_steps=10, max_tokens=100, max_cost_rub=None)
    wrapped = BudgetedCompletions(inner, budget)
    wrapped.create(model="unknown-model", messages=[])
    assert budget.total_tokens == 120

    with pytest.raises(BudgetExceededError):
        wrapped.create(model="unknown-model", messages=[])
    assert inner.calls == 1


def test_with_budget_keeps_none_and_does_not_wrap_twice():
    budget = SessionBudget()
    assert with_budget(None, budget) is None

    from app.parser import as_client

    client = as_client(object())
    wrapped = with_budget(client, budget)
    assert with_budget(wrapped, budget) is wrapped
