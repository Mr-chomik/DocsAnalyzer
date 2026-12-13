"""Единая точка извлечения текста договора: PDF, скан PDF или изображение.

PDF со слоем текста читается локально. Если текста нет совсем, файл целиком
уходит в Yandex Vision OCR; если пусты отдельные страницы, распознаются только
они. Изображения (JPG, PNG, TIFF) распознаются как одна страница.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from app.config import OCR_MAX_SCAN_PAGES
from app.ocr import OcrError, recognize_image, recognize_pdf, recognize_pdf_page
from app.pdf import (
    PdfError,
    PdfPage,
    pdf_page_bytes,
    read_pdf_pages,
    slice_pdf_pages,
)

IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
SUPPORTED_SUFFIXES = {".pdf", *IMAGE_MIME_TYPES}
SUPPORTED_HINT = "PDF, JPG, PNG или TIFF"


@dataclass(frozen=True)
class DocumentText:
    """Результат извлечения одного файла договора."""

    text: str
    ocr_used: bool = False
    ocr_pages: int = 0
    pages_total: int = 0
    truncated: bool = False
    note: str | None = None


def _display_name(filename: str) -> str:
    return " ".join((filename or "").split())[:160] or "без имени"


def _joined(pages: list[PdfPage]) -> str:
    return "\n\n".join(page.text for page in pages if page.text.strip())


def _scan_note(
    name: str,
    *,
    kind: str,
    pages: int,
    total: int,
    truncated: bool,
) -> str:
    if kind == "image":
        return (
            f"«{name}»: изображение распознано через Yandex Vision OCR."
        )
    if kind == "mixed":
        if truncated:
            return (
                f"«{name}»: распознано {pages} страниц без текстового слоя; "
                "остальные пропущены из-за лимита OCR."
            )
        return (
            f"«{name}»: распознано страниц без текстового слоя — {pages}."
        )
    if truncated:
        return (
            f"«{name}»: распознаны первые {pages} из {total} страниц "
            "(лимит OCR)."
        )
    return (
        f"«{name}»: скан распознан через Yandex Vision OCR "
        f"(страниц: {total})."
    )


def _extract_pdf(
    data: bytes,
    name: str,
    *,
    max_pages: int,
) -> DocumentText:
    pages = read_pdf_pages(BytesIO(data))
    total = len(pages)
    if total == 0:
        raise PdfError("PDF не содержит страниц")
    text_pages = [page for page in pages if page.text.strip()]
    if len(text_pages) == total:
        return DocumentText(text=_joined(text_pages), pages_total=total)

    if not text_pages:
        limit = max(1, int(max_pages))
        truncated = total > limit
        payload = (
            slice_pdf_pages(BytesIO(data), limit) if truncated else data
        )
        text = recognize_pdf(payload)
        recognized = min(total, limit)
        return DocumentText(
            text=text,
            ocr_used=True,
            ocr_pages=recognized,
            pages_total=total,
            truncated=truncated,
            note=_scan_note(
                name,
                kind="scan",
                pages=recognized,
                total=total,
                truncated=truncated,
            ),
        )

    parts: list[str] = []
    recognized = 0
    truncated = False
    for page in pages:
        if page.text.strip():
            parts.append(page.text)
            continue
        if recognized >= max(1, int(max_pages)):
            truncated = True
            continue
        parts.append(recognize_pdf_page(pdf_page_bytes(BytesIO(data), page.number)))
        recognized += 1
    return DocumentText(
        text="\n\n".join(part for part in parts if part.strip()),
        ocr_used=bool(recognized),
        ocr_pages=recognized,
        pages_total=total,
        truncated=truncated,
        note=(
            _scan_note(
                name,
                kind="mixed",
                pages=recognized,
                total=total,
                truncated=truncated,
            )
            if recognized
            else None
        ),
    )


def extract_document_text(
    data: bytes,
    filename: str,
    *,
    max_pages: int = OCR_MAX_SCAN_PAGES,
) -> DocumentText:
    """Извлекает текст из PDF или изображения, при необходимости через OCR."""
    if not data:
        raise PdfError("Файл пустой")
    suffix = Path(filename or "").suffix.lower()
    name = _display_name(filename)
    if suffix in IMAGE_MIME_TYPES:
        text = recognize_image(data, IMAGE_MIME_TYPES[suffix])
        return DocumentText(
            text=text,
            ocr_used=True,
            ocr_pages=1,
            pages_total=1,
            note=_scan_note(
                name, kind="image", pages=1, total=1, truncated=False
            ),
        )
    if suffix != ".pdf" and not data.lstrip().startswith(b"%PDF"):
        raise PdfError(f"Поддерживаются {SUPPORTED_HINT}")
    return _extract_pdf(data, name, max_pages=max_pages)


__all__ = [
    "DocumentText",
    "IMAGE_MIME_TYPES",
    "OcrError",
    "SUPPORTED_HINT",
    "SUPPORTED_SUFFIXES",
    "extract_document_text",
]
