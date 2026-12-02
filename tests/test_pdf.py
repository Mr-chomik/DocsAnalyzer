import io

import pytest
from pypdf import PdfWriter

from app.pdf import PdfError, extract_pdf_pages, extract_pdf_text


def _blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_missing_file_raises(tmp_path):
    with pytest.raises(PdfError, match="не найден"):
        extract_pdf_text(tmp_path / "missing.pdf")


def test_corrupt_file_raises(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf at all")
    with pytest.raises(PdfError):
        extract_pdf_text(path)


def test_blank_pdf_without_text_layer_is_rejected(tmp_path):
    path = tmp_path / "blank.pdf"
    path.write_bytes(_blank_pdf_bytes())
    with pytest.raises(PdfError, match="скан"):
        extract_pdf_pages(path)


def test_accepts_file_like_object():
    with pytest.raises(PdfError, match="скан"):
        extract_pdf_pages(io.BytesIO(_blank_pdf_bytes()))
