from types import SimpleNamespace

from app.cache import CachingCompletions, cache_savings_from_usage, cached_tokens


class FakeCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        message = SimpleNamespace(content="ok", refusal=None, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=None,
        )


def test_cache_returns_answer_without_second_call():
    inner = FakeCompletions()
    cache = CachingCompletions(inner)
    first = cache.create(model="m", messages=[{"role": "user", "content": "hi"}])
    second = cache.create(model="m", messages=[{"role": "user", "content": "hi"}])
    assert inner.calls == 1
    assert (cache.hits, cache.misses) == (1, 1)
    assert first.choices[0].message.content == second.choices[0].message.content


def test_cache_deep_copies_response():
    cache = CachingCompletions(FakeCompletions())
    first = cache.create(model="m", messages=[])
    first.choices[0].message.content = "changed"
    second = cache.create(model="m", messages=[])
    assert second.choices[0].message.content == "ok"


def test_cached_tokens_handles_missing_details():
    usage = SimpleNamespace(prompt_tokens=100, prompt_tokens_details=None)
    assert cached_tokens(usage) == 0
    assert cache_savings_from_usage(usage)["billable_input_tokens"] == 100
