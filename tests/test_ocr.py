import httpx
import pytest

from app.ocr import (
    OcrError,
    parse_recognition_pages,
    recognize_image,
    recognize_pdf,
)


def _fake_response_queue(monkeypatch, responses):
    queue = list(responses)
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return queue.pop(0)

    monkeypatch.setattr("app.ocr.httpx.request", fake_request)
    monkeypatch.setenv("YANDEX_API_KEY", "test-key")
    monkeypatch.setenv("YANDEX_FOLDER_ID", "test-folder")
    return calls


def test_parse_recognition_pages_orders_pages_and_skips_empty():
    raw = (
        '{"page":"1","result":{"textAnnotation":{"fullText":"Второй"}}}\n'
        '{"page":"0","result":{"textAnnotation":{"fullText":"Первый"}}}\n'
        '{"page":"2","result":{"textAnnotation":{"fullText":"   "}}}\n'
    )

    assert parse_recognition_pages(raw) == "Первый\n\nВторой"


def test_parse_recognition_pages_rejects_invalid_json():
    with pytest.raises(OcrError, match="некорректный ответ"):
        parse_recognition_pages("{not json}")


def test_recognize_image_sends_sync_request(monkeypatch):
    calls = _fake_response_queue(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={
                    "result": {
                        "textAnnotation": {"fullText": "CONTRACT 123\n"}
                    }
                },
            )
        ],
    )

    text = recognize_image(b"image-bytes", "image/png")

    assert text == "CONTRACT 123"
    method, url, kwargs = calls[0]
    assert method == "POST"
    assert url.endswith("/recognizeText")
    assert kwargs["json"]["mimeType"] == "image/png"
    assert kwargs["json"]["languageCodes"] == ["ru", "en"]
    assert kwargs["headers"]["Authorization"] == "Api-Key test-key"


def test_recognize_pdf_waits_for_operation_and_merges_pages(monkeypatch):
    pages = (
        '{"page":"0","result":{"textAnnotation":{"fullText":"Страница 1"}}}\n'
        '{"page":"1","result":{"textAnnotation":{"fullText":"Страница 2"}}}\n'
    )
    calls = _fake_response_queue(
        monkeypatch,
        [
            httpx.Response(200, json={"id": "operation-1"}),
            httpx.Response(200, json={"done": True}),
            httpx.Response(200, text=pages),
        ],
    )

    text = recognize_pdf(b"%PDF-scan")

    assert text == "Страница 1\n\nСтраница 2"
    assert calls[0][1].endswith("/recognizeTextAsync")
    assert "/operations/operation-1" in calls[1][1]
    assert calls[2][2]["params"] == {"operationId": "operation-1"}


def test_recognize_image_reports_api_error(monkeypatch):
    _fake_response_queue(
        monkeypatch,
        [httpx.Response(400, json={"message": "bad image"})],
    )

    with pytest.raises(OcrError, match="400.*bad image"):
        recognize_image(b"broken", "image/png")


def test_empty_ocr_text_is_rejected(monkeypatch):
    _fake_response_queue(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={"result": {"textAnnotation": {"fullText": "  "}}},
            )
        ],
    )

    with pytest.raises(OcrError, match="Не удалось распознать"):
        recognize_image(b"blank", "image/png")


def test_missing_credentials_are_reported(monkeypatch):
    monkeypatch.delenv("YANDEX_API_KEY", raising=False)
    monkeypatch.delenv("YANDEX_FOLDER_ID", raising=False)

    with pytest.raises(OcrError, match="не настроено"):
        recognize_image(b"image", "image/png")


def test_failed_operation_is_reported(monkeypatch):
    _fake_response_queue(
        monkeypatch,
        [
            httpx.Response(200, json={"id": "operation-2"}),
            httpx.Response(200, json={"done": True, "error": "bad scan"}),
        ],
    )

    with pytest.raises(OcrError, match="bad scan"):
        recognize_pdf(b"%PDF-scan")
