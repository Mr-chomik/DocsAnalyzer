"""Настройки проекта: модели Yandex Foundation Models и клиент API."""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "")

# Роутер выбирает модель по типу задачи (SDD §9).
FAST_MODEL = f"gpt://{FOLDER_ID}/qwen3.6-35b-a3b/latest"
STRONG_MODEL = f"gpt://{FOLDER_ID}/qwen3-235b-a22b-fp8/latest"

DOC_EMBEDDING_MODEL = f"emb://{FOLDER_ID}/text-embeddings-v2-doc/latest"
QUERY_EMBEDDING_MODEL = f"emb://{FOLDER_ID}/text-embeddings-v2-query/latest"

REQUEST_TIMEOUT_SECONDS = 60
MAX_TOOL_STEPS = 8


def build_client() -> OpenAI:
    """Создаёт OpenAI-совместимый клиент к Yandex Foundation Models."""
    api_key = os.getenv("YANDEX_API_KEY", "")
    if not api_key or not FOLDER_ID:
        raise RuntimeError("Заполните YANDEX_API_KEY и YANDEX_FOLDER_ID в .env")
    return OpenAI(
        api_key=api_key,
        project=FOLDER_ID,
        base_url="https://ai.api.cloud.yandex.net/v1",
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=1,
    )
