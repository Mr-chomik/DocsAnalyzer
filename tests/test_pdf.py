import io

import pytest
from pypdf import PdfWriter

from app.pdf import (
    PdfError,
    extract_pdf_pages,
    extract_pdf_text,
    pdf_page_bytes,
    pdf_page_count,
    slice_pdf_pages,
)


def _blank_pdf_bytes(pages: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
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


def test_page_count_and_slice():
    data = _blank_pdf_bytes(3)
    assert pdf_page_count(io.BytesIO(data)) == 3

    sliced = slice_pdf_pages(io.BytesIO(data), 2)

    assert pdf_page_count(io.BytesIO(sliced)) == 2


def test_page_bytes_returns_single_page():
    data = _blank_pdf_bytes(3)

    single = pdf_page_bytes(io.BytesIO(data), 2)

    assert pdf_page_count(io.BytesIO(single)) == 1


def test_page_bytes_rejects_out_of_range():
    with pytest.raises(PdfError, match="не найдена"):
        pdf_page_bytes(io.BytesIO(_blank_pdf_bytes(1)), 2)
