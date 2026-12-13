"""Извлечение текста из PDF: слой текста и постраничная работа с файлом.

Сканы обрабатываются отдельно в ``app/ocr.py``: здесь только чтение PDF и
подготовка страниц, чтобы OCR-модуль не зависел от структуры PDF.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

try:  # pragma: no cover - зависит от окружения
    from pypdf import PdfReader, PdfWriter
except ImportError:  # pragma: no cover
    PdfReader = None
    PdfWriter = None


class PdfError(ValueError):
    pass


class PdfNoTextError(PdfError):
    """В PDF нет слоя текста: вероятно, это скан."""


@dataclass(frozen=True)
class PdfPage:
    number: int
    text: str


def _open_reader(source):
    if PdfReader is None:  # pragma: no cover
        raise PdfError("Не установлена библиотека pypdf")
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        return PdfReader(source)
    path = Path(source)
    if not path.exists():
        raise PdfError(f"Файл не найден: {path}")
    return PdfReader(str(path))


def read_pdf_pages(source) -> list[PdfPage]:
    """Возвращает все страницы PDF с номерами, даже если текста нет.

    ``extract_pdf_pages`` оставлен строгим для существующих вызовов: он
    отклоняет скан. Новая логика распознавания использует этот метод, чтобы
    увидеть пустые страницы и передать их в OCR.
    """
    try:
        reader = _open_reader(source)
        pages: list[PdfPage] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                raise PdfError(f"Не удалось извлечь текст страницы {number}") from exc
            pages.append(PdfPage(number=number, text=text))
        return pages
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError("Не удалось прочитать PDF") from exc


def extract_pdf_pages(source) -> list[PdfPage]:
    """Страницы PDF с текстом; скан без слоя текста вызывает PdfNoTextError."""
    pages = read_pdf_pages(source)
    if not any(page.text.strip() for page in pages):
        raise PdfNoTextError("В PDF нет извлекаемого текста (возможно, это скан)")
    return pages


def extract_pdf_text(source) -> str:
    return "\n\n".join(
        page.text for page in extract_pdf_pages(source) if page.text.strip()
    )


def pdf_page_count(source) -> int:
    """Число страниц в PDF."""
    try:
        return len(_open_reader(source).pages)
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError("Не удалось прочитать PDF") from exc


def slice_pdf_pages(source, limit: int) -> bytes:
    """Первые ``limit`` страниц PDF в виде нового файла (для лимита OCR)."""
    if PdfWriter is None:  # pragma: no cover
        raise PdfError("Не установлена библиотека pypdf")
    if limit <= 0:
        raise PdfError("Лимит страниц должен быть положительным")
    try:
        reader = _open_reader(source)
        writer = PdfWriter()
        for page in reader.pages[:limit]:
            writer.add_page(page)
        buffer = io.BytesIO()
        writer.write(buffer)
        return buffer.getvalue()
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError("Не удалось подготовить страницы PDF") from exc


def pdf_page_bytes(source, number: int) -> bytes:
    """Одна страница PDF (нумерация с единицы) в виде нового файла."""
    if PdfWriter is None:  # pragma: no cover
        raise PdfError("Не установлена библиотека pypdf")
    try:
        reader = _open_reader(source)
        pages = reader.pages
        if number < 1 or number > len(pages):
            raise PdfError(f"Страница {number} не найдена в PDF")
        writer = PdfWriter()
        writer.add_page(pages[number - 1])
        buffer = io.BytesIO()
        writer.write(buffer)
        return buffer.getvalue()
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError(f"Не удалось подготовить страницу {number}") from exc
