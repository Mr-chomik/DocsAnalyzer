"""Распознавание сканов через Yandex Vision OCR.

Локальные OCR-модели не используются: изображения и PDF без текстового слоя
отправляются в Yandex Vision OCR тем же API-ключом и каталогом, что и модели
Foundation Models. Текст скана считается недоверенным и дальше проходит
обычную проверку safety-агентом.
"""

from __future__ import annotations

import base64
import json
import os
import time

import httpx

from app.config import OCR_TOTAL_TIMEOUT_SECONDS, REQUEST_TIMEOUT_SECONDS

OCR_ENDPOINT = "https://ocr.api.cloud.yandex.net/ocr/v1/recognizeText"
OCR_ASYNC_ENDPOINT = "https://ocr.api.cloud.yandex.net/ocr/v1/recognizeTextAsync"
OCR_RESULT_ENDPOINT = "https://ocr.api.cloud.yandex.net/ocr/v1/getRecognition"
OPERATIONS_ENDPOINT = "https://operation.api.cloud.yandex.net/operations"

OCR_LANGUAGES = ("ru", "en")
OCR_MODEL = "page"
OCR_POLL_INTERVAL_SECONDS = 1.0
RETRY_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504, 529}


class OcrError(ValueError):
    pass


def _credentials() -> tuple[str, str]:
    api_key = os.getenv("YANDEX_API_KEY", "").strip()
    folder_id = os.getenv("YANDEX_FOLDER_ID", "").strip()
    if not api_key or not folder_id:
        raise OcrError(
            "Распознавание сканов не настроено: заполните "
            "YANDEX_API_KEY и YANDEX_FOLDER_ID в .env"
        )
    return api_key, folder_id


def _headers() -> dict[str, str]:
    api_key, folder_id = _credentials()
    return {
        "Authorization": f"Api-Key {api_key}",
        "x-folder-id": folder_id,
        "x-data-logging-enabled": "false",
    }


def _error_message(response: httpx.Response) -> str:
    message = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        message = str(payload.get("message") or "").strip()
        if not message:
            error = payload.get("error")
            if isinstance(error, dict):
                message = str(error.get("message") or "").strip()
    if not message:
        message = (response.text or "").strip()[:300]
    suffix = f": {message}" if message else ""
    return f"Yandex Vision OCR вернул ошибку {response.status_code}{suffix}"


def _request(method: str, url: str, **kwargs) -> httpx.Response:
    """Один повтор для временных ошибок сервиса; таймауты не повторяем."""
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            response = httpx.request(
                method,
                url,
                timeout=REQUEST_TIMEOUT_SECONDS,
                **kwargs,
            )
        except httpx.HTTPError as exc:
            raise OcrError("Сервис распознавания сканов недоступен") from exc
        if (
            response.status_code in RETRY_STATUS_CODES
            and attempt == 0
        ):
            last_error = OcrError(_error_message(response))
            time.sleep(0.5)
            continue
        return response
    raise last_error or OcrError("Сервис распознавания сканов недоступен")


def _payload(data: bytes, mime_type: str) -> dict:
    return {
        "mimeType": mime_type,
        "languageCodes": list(OCR_LANGUAGES),
        "model": OCR_MODEL,
        "content": base64.b64encode(data).decode("ascii"),
    }


def _sync_text(payload: dict) -> str:
    response = _request("POST", OCR_ENDPOINT, headers=_headers(), json=payload)
    if response.status_code != 200:
        raise OcrError(_error_message(response))
    try:
        body = response.json()
    except ValueError as exc:
        raise OcrError("Yandex Vision OCR вернул некорректный ответ") from exc
    text = (
        ((body.get("result") or {}).get("textAnnotation") or {}).get("fullText")
        or ""
    )
    if not text.strip():
        raise OcrError("Не удалось распознать текст на скане")
    return text.strip()


def recognize_image(data: bytes, mime_type: str) -> str:
    """Распознаёт одно изображение (JPEG, PNG, TIFF)."""
    if not data:
        raise OcrError("Файл изображения пустой")
    if not mime_type.startswith("image/"):
        raise OcrError("Неподдерживаемый формат изображения")
    return _sync_text(_payload(data, mime_type))


def recognize_pdf_page(data: bytes) -> str:
    """Распознаёт одну страницу PDF через синхронный метод."""
    if not data:
        raise OcrError("Файл PDF пустой")
    return _sync_text(_payload(data, "application/pdf"))


def parse_recognition_pages(raw: str) -> str:
    """Собирает текст страниц из NDJSON-ответа ``getRecognition``.

    Сервис отдаёт по одному JSON-объекту на страницу, без внешнего массива.
    Порядок восстанавливается по полю ``page``; если его нет — по ответу.
    """
    decoder = json.JSONDecoder()
    entries: list[tuple[int, str]] = []
    index = 0
    while index < len(raw):
        while index < len(raw) and raw[index].isspace():
            index += 1
        if index >= len(raw):
            break
        try:
            item, index = decoder.raw_decode(raw, index)
        except json.JSONDecodeError as exc:
            raise OcrError("Yandex Vision OCR вернул некорректный ответ") from exc
        if not isinstance(item, dict):
            continue
        page = item.get("page")
        try:
            order = int(page)
        except (TypeError, ValueError):
            order = len(entries)
        annotation = (item.get("result") or {}).get("textAnnotation") or {}
        text = annotation.get("fullText") or ""
        if text.strip():
            entries.append((order, text.strip()))
    entries.sort(key=lambda entry: entry[0])
    return "\n\n".join(text for _, text in entries)


def recognize_pdf(data: bytes) -> str:
    """Распознаёт PDF без текстового слоя через асинхронный метод.

    Вызывающий код передаёт уже подготовленный PDF: страницы сверх лимита
    отрезаются заранее, чтобы не оплачивать их распознавание.
    """
    if not data:
        raise OcrError("Файл PDF пустой")
    response = _request(
        "POST",
        OCR_ASYNC_ENDPOINT,
        headers=_headers(),
        json=_payload(data, "application/pdf"),
    )
    if response.status_code != 200:
        raise OcrError(_error_message(response))
    try:
        operation_id = response.json().get("id")
    except ValueError as exc:
        raise OcrError("Yandex Vision OCR вернул некорректный ответ") from exc
    if not operation_id:
        raise OcrError("Yandex Vision OCR не вернул идентификатор операции")

    deadline = time.monotonic() + OCR_TOTAL_TIMEOUT_SECONDS
    while True:
        operation = _request(
            "GET",
            f"{OPERATIONS_ENDPOINT}/{operation_id}",
            headers=_headers(),
        )
        if operation.status_code != 200:
            raise OcrError(_error_message(operation))
        try:
            body = operation.json()
        except ValueError as exc:
            raise OcrError(
                "Yandex Vision OCR вернул некорректный статус операции"
            ) from exc
        if body.get("error"):
            raise OcrError(
                "Yandex Vision OCR не смог распознать скан: "
                f"{body.get('error')}"
            )
        if body.get("done"):
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise OcrError(
                "Распознавание скана не завершилось за "
                f"{int(OCR_TOTAL_TIMEOUT_SECONDS)} с"
            )
        time.sleep(min(OCR_POLL_INTERVAL_SECONDS, remaining))

    result = _request(
        "GET",
        OCR_RESULT_ENDPOINT,
        headers=_headers(),
        params={"operationId": operation_id},
    )
    if result.status_code != 200:
        raise OcrError(_error_message(result))
    text = parse_recognition_pages(result.text)
    if not text.strip():
        raise OcrError("Не удалось распознать текст на скане")
    return text
