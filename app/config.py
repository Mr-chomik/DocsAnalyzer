"""Настройки проекта: модели Yandex Foundation Models и клиент API."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "")


def _model_uri(name: str) -> str:
    return f"gpt://{FOLDER_ID}/{name}/latest"


# Имена моделей можно переопределить в .env, не меняя код: в разных каталогах
# Yandex Cloud доступен разный набор моделей. Значения по умолчанию выбраны из
# фактически доступных в учебном каталоге.
FAST_MODEL_NAME = os.getenv("YANDEX_FAST_MODEL", "").strip() or "qwen3.6-35b-a3b"
STRONG_MODEL_NAME = (
    os.getenv("YANDEX_STRONG_MODEL", "").strip() or "yandexgpt-5-pro"
)
# Отдельная модель для safety-классификатора: быстрая и без длинных
# рассуждений, чтобы JSON-вердикт не обрезался по лимиту токенов.
GUARD_MODEL_NAME = (
    os.getenv("YANDEX_GUARD_MODEL", "").strip() or "yandexgpt-5.1"
)
FALLBACK_MODEL_NAME = (
    os.getenv("YANDEX_FALLBACK_MODEL", "").strip() or "yandexgpt"
)

# Роутер выбирает модель по типу задачи (SDD §9).
FAST_MODEL = _model_uri(FAST_MODEL_NAME)
STRONG_MODEL = _model_uri(STRONG_MODEL_NAME)
GUARD_MODEL = _model_uri(GUARD_MODEL_NAME)
FALLBACK_MODEL = _model_uri(FALLBACK_MODEL_NAME)

DOC_EMBEDDING_MODEL = f"emb://{FOLDER_ID}/text-embeddings-v2-doc/latest"
QUERY_EMBEDDING_MODEL = f"emb://{FOLDER_ID}/text-embeddings-v2-query/latest"

REQUEST_TIMEOUT_SECONDS = 60
MAX_TOOL_STEPS = 8


def _env_positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


# Общий бюджет одной сессии: ограничивает суммарный расход всех вызовов моделей
# и число шагов инструментов (RAG, MCP), а не только отдельный запрос.
MAX_SESSION_TOKENS = _env_positive_int("MAX_SESSION_TOKENS", 60_000)
SESSION_BUDGET_RUB = _env_positive_float("SESSION_BUDGET_RUB", 100.0)

# Ошибки доступа к модели: каталог существует, но конкретная модель в нём
# недоступна (например, 403 Forbidden на gpt://.../model/latest).
MODEL_ACCESS_STATUS_CODES = {403, 404}


def _is_model_access_error(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in MODEL_ACCESS_STATUS_CODES


class ModelFallbackCompletions:
    """Повторяет запрос на резервной модели, если запрошенная недоступна."""

    def __init__(self, inner, *, fallback_model: str = FALLBACK_MODEL):
        self._inner = inner
        self._fallback_model = fallback_model
        self.fallback_used = False

    def create(self, **kwargs):
        model = kwargs.get("model")
        try:
            return self._inner.create(**kwargs)
        except Exception as exc:
            if (
                not _is_model_access_error(exc)
                or not model
                or model == self._fallback_model
            ):
                raise
            self.fallback_used = True
            fallback_kwargs = dict(kwargs)
            fallback_kwargs["model"] = self._fallback_model
            return self._inner.create(**fallback_kwargs)


def build_client() -> OpenAI:
    """Создаёт OpenAI-совместимый клиент к Yandex Foundation Models."""
    api_key = os.getenv("YANDEX_API_KEY", "")
    if not api_key or not FOLDER_ID:
        raise RuntimeError("Заполните YANDEX_API_KEY и YANDEX_FOLDER_ID в .env")
    client = OpenAI(
        api_key=api_key,
        project=FOLDER_ID,
        base_url="https://ai.api.cloud.yandex.net/v1",
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=1,
    )
    client.chat.completions = ModelFallbackCompletions(client.chat.completions)
    return client
