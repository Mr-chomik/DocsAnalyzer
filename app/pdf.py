"""Извлечение текста из PDF (нижняя граница — слой текста, без OCR)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:  # pragma: no cover - зависит от окружения
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None


class PdfError(ValueError):
    pass


@dataclass(frozen=True)
class PdfPage:
    number: int
    text: str


def _open_reader(source):
    if hasattr(source, "read"):
        return PdfReader(source)
    path = Path(source)
    if not path.exists():
        raise PdfError(f"Файл не найден: {path}")
    return PdfReader(str(path))


def extract_pdf_pages(source) -> list[PdfPage]:
    """Возвращает страницы PDF с номерами; source — путь или file-like объект."""
    if PdfReader is None:  # pragma: no cover
        raise PdfError("Не установлена библиотека pypdf")
    try:
        reader = _open_reader(source)
        pages: list[PdfPage] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                raise PdfError(f"Не удалось извлечь текст страницы {number}") from exc
            pages.append(PdfPage(number=number, text=text))
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError("Не удалось прочитать PDF") from exc
    if not any(page.text.strip() for page in pages):
        raise PdfError("В PDF нет извлекаемого текста (возможно, это скан)")
    return pages


def extract_pdf_text(source) -> str:
    return "\n\n".join(
        page.text for page in extract_pdf_pages(source) if page.text.strip()
    )
