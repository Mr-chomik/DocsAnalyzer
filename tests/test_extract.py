import io

import pytest
from pypdf import PdfWriter

from app.extract import extract_document_text
from app.pdf import PdfError, PdfPage


def _blank_pdf_bytes(pages: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_with_text_layer_does_not_call_ocr(monkeypatch):
    monkeypatch.setattr(
        "app.extract.read_pdf_pages",
        lambda source: [PdfPage(1, "Первый"), PdfPage(2, "Второй")],
    )
    monkeypatch.setattr(
        "app.extract.recognize_pdf",
        lambda data: pytest.fail("OCR не должен вызываться для текста"),
    )

    result = extract_document_text(b"%PDF-1.4", "договор.pdf")

    assert result.text == "Первый\n\nВторой"
    assert result.ocr_used is False
    assert result.note is None


def test_scanned_pdf_uses_ocr_and_counts_pages(monkeypatch):
    monkeypatch.setattr(
        "app.extract.read_pdf_pages",
        lambda source: [PdfPage(1, ""), PdfPage(2, "")],
    )
    seen = {}

    def fake_recognize(data):
        seen["data"] = data
        return "Скан целиком"

    monkeypatch.setattr("app.extract.recognize_pdf", fake_recognize)

    result = extract_document_text(b"%PDF-scan", "scan.pdf")

    assert result.text == "Скан целиком"
    assert result.ocr_used is True
    assert result.ocr_pages == 2
    assert result.pages_total == 2
    assert result.truncated is False
    assert seen["data"] == b"%PDF-scan"
    assert "Yandex Vision OCR" in result.note


def test_scanned_pdf_respects_page_limit(monkeypatch):
    monkeypatch.setattr(
        "app.extract.read_pdf_pages",
        lambda source: [PdfPage(number, "") for number in range(1, 6)],
    )
    sliced = {}

    def fake_slice(source, limit):
        sliced["limit"] = limit
        return b"%PDF-sliced"

    monkeypatch.setattr("app.extract.slice_pdf_pages", fake_slice)
    monkeypatch.setattr(
        "app.extract.recognize_pdf", lambda data: "Первые страницы"
    )

    result = extract_document_text(
        b"%PDF-scan", "scan.pdf", max_pages=2
    )

    assert sliced["limit"] == 2
    assert result.ocr_pages == 2
    assert result.pages_total == 5
    assert result.truncated is True
    assert "первые 2 из 5" in result.note


def test_mixed_pdf_recognizes_only_empty_pages(monkeypatch):
    monkeypatch.setattr(
        "app.extract.read_pdf_pages",
        lambda source: [PdfPage(1, "Текстовый слой"), PdfPage(2, "")],
    )
    monkeypatch.setattr(
        "app.extract.pdf_page_bytes", lambda source, number: b"page-2"
    )
    seen = {}

    def fake_page(data):
        seen["data"] = data
        return "Распознанная страница"

    monkeypatch.setattr("app.extract.recognize_pdf_page", fake_page)

    result = extract_document_text(b"%PDF-mixed", "mixed.pdf")

    assert result.text == "Текстовый слой\n\nРаспознанная страница"
    assert result.ocr_used is True
    assert result.ocr_pages == 1
    assert seen["data"] == b"page-2"
    assert "страниц без текстового слоя — 1" in result.note


def test_image_is_recognized_as_single_page(monkeypatch):
    seen = {}

    def fake_image(data, mime_type):
        seen["mime"] = mime_type
        return "Текст со скана"

    monkeypatch.setattr("app.extract.recognize_image", fake_image)

    result = extract_document_text(b"image-bytes", "скан.PNG")

    assert result.text == "Текст со скана"
    assert result.ocr_used is True
    assert result.ocr_pages == 1
    assert seen["mime"] == "image/png"
    assert "изображение распознано" in result.note


def test_unsupported_extension_is_rejected():
    with pytest.raises(PdfError, match="Поддерживаются PDF"):
        extract_document_text(b"plain text", "notes.txt")


def test_empty_file_is_rejected():
    with pytest.raises(PdfError, match="пустой"):
        extract_document_text(b"", "scan.pdf")


def test_real_blank_pdf_goes_to_ocr(monkeypatch):
    monkeypatch.setattr(
        "app.extract.recognize_pdf", lambda data: "Распознанный скан"
    )

    result = extract_document_text(_blank_pdf_bytes(1), "blank.pdf")

    assert result.text == "Распознанный скан"
    assert result.ocr_used is True
