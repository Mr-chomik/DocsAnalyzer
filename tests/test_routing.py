import pytest

from app.config import FAST_MODEL, STRONG_MODEL
from app.routing import (
    FallbackCompletions,
    RoutingCompletions,
    choose_model,
    is_retryable_error,
)


class _Retryable(Exception):
    status_code = 503


class APIConnectionError(Exception):
    pass


def test_retryable_status_codes():
    assert is_retryable_error(_Retryable())
    assert is_retryable_error(APIConnectionError())
    assert not is_retryable_error(ValueError("bad request"))


def test_choose_model_by_length_and_markers():
    assert choose_model("Привет") == FAST_MODEL
    assert choose_model("Проверь, пожалуйста, штрафы в договоре") == STRONG_MODEL
    assert choose_model("а" * 61) == STRONG_MODEL


class FlakyCompletions:
    def __init__(self):
        self.models = []

    def create(self, **kwargs):
        self.models.append(kwargs["model"])
        if len(self.models) == 1:
            raise _Retryable()
        return "ok"


class AlwaysFailsCompletions:
    def create(self, **kwargs):
        raise ValueError("bad request")


class EchoModelCompletions:
    def __init__(self):
        self.models = []

    def create(self, **kwargs):
        self.models.append(kwargs["model"])
        return "ok"


def test_fallback_retries_strong_on_fast_model():
    inner = FlakyCompletions()
    fallback = FallbackCompletions(inner, fallback_model=FAST_MODEL)
    assert fallback.create(model=STRONG_MODEL, messages=[]) == "ok"
    assert inner.models == [STRONG_MODEL, FAST_MODEL]
    assert fallback.fallback_used_count == 1


def test_fallback_does_not_retry_non_retryable_error():
    fallback = FallbackCompletions(AlwaysFailsCompletions())
    with pytest.raises(ValueError):
        fallback.create(model=STRONG_MODEL, messages=[])


def test_routing_completions_picks_model_when_absent():
    inner = EchoModelCompletions()
    routing = RoutingCompletions(inner)
    routing.create(messages=[{"role": "user", "content": "Привет"}])
    routing.create(messages=[{"role": "user", "content": "Проверь штрафы"}])
    assert inner.models == [FAST_MODEL, STRONG_MODEL]


def test_routing_completions_keeps_explicit_model():
    inner = EchoModelCompletions()
    RoutingCompletions(inner).create(model=STRONG_MODEL, messages=[])
    assert inner.models == [STRONG_MODEL]
