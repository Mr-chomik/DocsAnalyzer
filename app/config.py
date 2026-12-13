"""Настройки проекта: модели Yandex Foundation Models и клиент API."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "")


def _model_uri(name: str) -> str:
    return f"gpt://{FOLDER_ID}/{name}/latest"


# Имена моделей можно переопределить в .env, не меняя код: в разных каталогах
# Yandex Cloud доступен разный набор моделей. Значения по умолчанию подобраны
# под задачу каждого агента и сверены с прайсом Yandex AI Studio (тарифы и
# обоснование — app/monitoring.py и SDD §9, §17):
# - Orchestrator (план и резюме): Alice AI LLM Flash — самая дешёвая модель,
#   которая стабильно возвращает валидный JSON-план и короткое резюме;
# - Safety-классификатор: та же дешёвая flash-модель. В production-пути
#   (regex-слой + LLM) на attacks/cases.jsonl она даёт 6/6 перехватов и 0
#   ложных срабатываний на 8 обычных запросах; YandexGPT Pro 5.1 пропускает
#   отравленный RAG-фрагмент. Стоимость классификации ниже в 8 раз.
# - Legal и Financial: YandexGPT Pro 5.1 — отвечает коротко и со ссылками на
#   нормы; reasoning-модели упираются в лимит вывода отчёта 2000 токенов и
#   возвращают обрезанный ответ.
FAST_MODEL_NAME = (
    os.getenv("YANDEX_FAST_MODEL", "").strip() or "aliceai-llm-flash"
)
STRONG_MODEL_NAME = (
    os.getenv("YANDEX_STRONG_MODEL", "").strip() or "yandexgpt-5.1"
)
GUARD_MODEL_NAME = (
    os.getenv("YANDEX_GUARD_MODEL", "").strip() or "aliceai-llm-flash"
)
# Резервная модель должна быть из прайса, чтобы расход оставался известным:
# при 403/404 на fast-модель план и резюме продолжат работать на strong.
FALLBACK_MODEL_NAME = (
    os.getenv("YANDEX_FALLBACK_MODEL", "").strip() or "yandexgpt-5.1"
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

# Лимит текста договора для одного агента: хвост длинного документа не
# передаётся модели, чтобы уложиться в контекст и бюджет. Веб-интерфейс
# предупреждает пользователя, когда загруженный договор длиннее лимита.
MAX_CONTRACT_CHARS = 24_000

# Сколько PDF можно приложить к одному запросу. Тексты объединяются в один
# договор с заголовками по именам файлов; ограничение проверяют и форма, и API.
MAX_CONTRACT_FILES = 3

# Сканы распознаёт Yandex Vision OCR тем же ключом и каталогом, что и модели.
# Один HTTP-запрос к OCR ограничен общим таймаутом 60 с, ожидание асинхронной
# операции — тем же лимитом. Страницы сверх лимита не отправляются в OCR:
# это ограничивает стоимость и время на больших сканах.
OCR_MAX_SCAN_PAGES = _env_positive_int("MAX_SCAN_PAGES", 30)
OCR_TOTAL_TIMEOUT_SECONDS = 60.0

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
