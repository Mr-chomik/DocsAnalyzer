from app.config import ModelFallbackCompletions


class _StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class _Completions:
    def __init__(self, failures=0):
        self.failures = failures
        self.models = []

    def create(self, **kwargs):
        self.models.append(kwargs.get("model"))
        if self.failures:
            self.failures -= 1
            raise _StatusError(403)
        return "ok"


def test_fallback_retries_unavailable_model():
    inner = _Completions(failures=1)
    completions = ModelFallbackCompletions(inner, fallback_model="gpt://f/yandexgpt-5.1/latest")
    result = completions.create(model="gpt://f/strong/latest", messages=[])
    assert result == "ok"
    assert inner.models == [
        "gpt://f/strong/latest",
        "gpt://f/yandexgpt-5.1/latest",
    ]
    assert completions.fallback_used is True


def test_fallback_does_not_retry_other_errors():
    inner = _Completions()
    inner.create = lambda **kwargs: (_ for _ in ()).throw(_StatusError(500))
    completions = ModelFallbackCompletions(inner, fallback_model="gpt://f/yandexgpt-5.1/latest")
    try:
        completions.create(model="gpt://f/strong/latest", messages=[])
    except _StatusError as exc:
        assert exc.status_code == 500
    else:
        raise AssertionError("ошибка 500 должна пробрасываться")
    assert completions.fallback_used is False


def test_fallback_stops_when_fallback_model_also_fails():
    inner = _Completions(failures=2)
    completions = ModelFallbackCompletions(inner, fallback_model="gpt://f/yandexgpt-5.1/latest")
    try:
        completions.create(model="gpt://f/strong/latest", messages=[])
    except _StatusError as exc:
        assert exc.status_code == 403
    else:
        raise AssertionError("повторная ошибка должна пробрасываться")
    assert inner.models == [
        "gpt://f/strong/latest",
        "gpt://f/yandexgpt-5.1/latest",
    ]
