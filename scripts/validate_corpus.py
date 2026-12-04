"""Проверка корпуса RAG перед сборкой индекса.

Запуск:
    python -m scripts.validate_corpus
    python -m scripts.validate_corpus --docs-dir docs --strict

Проверяет число документов, объём, заголовки, секции, дубли заголовков и размер
чанков после чанкинга. Код возврата 1, если корпус не соответствует минимуму ТЗ.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from app.rag import MAX_CHUNK_CHARS, load_norm_documents

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs"
CHARS_PER_PAGE = 1800
MIN_DOCUMENTS = 10
MAX_DOCUMENTS = 20
MIN_PAGES = 50
TARGET_PAGES = 100


@dataclass
class DocumentStats:
    filename: str
    title: str
    sections: int
    chars: int
    pages: int
    has_source: bool


def _is_corpus_file(path: Path) -> bool:
    return path.suffix.lower() == ".md" and not (
        path.name.lower().startswith(("readme", "sources"))
        or path.name.startswith("_")
    )


def collect(docs_dir: Path) -> list[DocumentStats]:
    stats: list[DocumentStats] = []
    for path in sorted(docs_dir.glob("*.md")):
        if not _is_corpus_file(path):
            continue
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else ""
        sections = len(re.findall(r"^##\s+\S", text, re.MULTILINE))
        pages = max(1, round(len(text) / CHARS_PER_PAGE))
        stats.append(
            DocumentStats(
                filename=path.name,
                title=title,
                sections=sections,
                chars=len(text),
                pages=pages,
                has_source="<!-- source:" in text,
            )
        )
    return stats


def validate(docs_dir: Path, *, strict: bool = False) -> int:
    if not docs_dir.exists():
        print(f"Каталог не найден: {docs_dir}", file=sys.stderr)
        return 1
    stats = collect(docs_dir)
    errors: list[str] = []
    warnings: list[str] = []

    if len(stats) < MIN_DOCUMENTS:
        errors.append(
            f"документов {len(stats)}, нужно минимум {MIN_DOCUMENTS}"
        )
    if len(stats) > MAX_DOCUMENTS:
        warnings.append(
            f"документов {len(stats)}, больше рекомендованных {MAX_DOCUMENTS}"
        )

    total_pages = sum(item.pages for item in stats)
    total_chars = sum(item.chars for item in stats)
    total_sections = sum(item.sections for item in stats)
    if total_pages < MIN_PAGES:
        errors.append(f"страниц ~{total_pages}, нужно минимум {MIN_PAGES}")
    elif total_pages < TARGET_PAGES:
        warnings.append(
            f"страниц ~{total_pages}, цель ТЗ {TARGET_PAGES}+ (минимум {MIN_PAGES})"
        )
    if strict and total_pages < TARGET_PAGES:
        errors.append(f"strict: страниц ~{total_pages}, нужно {TARGET_PAGES}+")

    titles: dict[str, str] = {}
    for item in stats:
        if not item.title:
            errors.append(f"{item.filename}: нет заголовка # ...")
        if item.sections == 0:
            errors.append(f"{item.filename}: нет секций ## ...")
        if not item.has_source:
            warnings.append(f"{item.filename}: нет комментария <!-- source: ... -->")
        if item.title:
            if item.title in titles:
                warnings.append(
                    f"{item.filename}: повторяет заголовок {titles[item.title]}"
                )
            titles[item.title] = item.filename

    chunks = load_norm_documents(docs_dir)
    oversized = [
        chunk
        for chunk in chunks
        if len(chunk.text) > MAX_CHUNK_CHARS + 200
    ]
    if oversized:
        errors.append(
            f"{len(oversized)} чанков длиннее {MAX_CHUNK_CHARS + 200} символов "
            f"(например, {oversized[0].doc_id})"
        )

    print(
        f"Корпус: {len(stats)} документов, {total_sections} секций, "
        f"~{total_pages} стр., {total_chars} символов, {len(chunks)} чанков"
    )
    print()
    print(f"{'файл':32} {'статей':>7} {'симв.':>8} {'стр.':>6}")
    for item in stats:
        print(
            f"{item.filename:32} {item.sections:7d} {item.chars:8d} "
            f"{item.pages:6d}"
        )
    print()
    if warnings:
        print("Предупреждения:")
        for warning in warnings:
            print(f"  - {warning}")
    if errors:
        print("Ошибки:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("Корпус прошёл проверку.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    return validate(args.docs_dir, strict=args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
