"""Удаляет навигационные ссылки и служебные строки из markdown-корпуса.

Импорт с legalacts.ru сохраняет ссылки на соседние статьи:

    < Статья 329. Способы обеспечения исполнения обязательств
    >Статья 331. Форма соглашения о неустойке

Эти строки не являются текстом нормы, но попадают в чанки и в поисковый
индекс. Скрипт проходит по `docs/*.md`, убирает такие строки и служебные
пометки редакций, затем пересчитывает таблицу `docs/SOURCES.md`.

Запуск:
    python -m scripts.clean_corpus
    python -m scripts.clean_corpus --check   # только показать, что изменится
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from app.rag import strip_navigation_lines
from scripts.import_norm import DEFAULT_DOCS_DIR, write_sources

SOURCE_RE = re.compile(r"<!--\s*source:\s*(\S+)\s*-->")


def _is_corpus_file(path: Path) -> bool:
    return path.suffix.lower() == ".md" and not (
        path.name.lower().startswith(("readme", "sources"))
        or path.name.startswith("_")
    )


def _stats(path: Path, text: str) -> dict:
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    source_match = SOURCE_RE.search(text)
    return {
        "filename": path.name,
        "title": title_match.group(1).strip() if title_match else path.stem,
        "articles": len(re.findall(r"^##\s+\S", text, re.MULTILINE)),
        "chars": len(text),
        "source": source_match.group(1) if source_match else "",
    }


def clean(docs_dir: Path, *, check: bool = False) -> int:
    if not docs_dir.exists():
        print(f"Каталог не найден: {docs_dir}", file=sys.stderr)
        return 1

    changed: list[tuple[str, int, int]] = []
    entries: list[dict] = []
    for path in sorted(docs_dir.glob("*.md")):
        if not _is_corpus_file(path):
            continue
        original = path.read_text(encoding="utf-8")
        cleaned = strip_navigation_lines(original) + "\n"
        entries.append(_stats(path, cleaned))
        if cleaned != original:
            changed.append((path.name, len(original), len(cleaned)))
            if not check:
                path.write_text(cleaned, encoding="utf-8")

    if check:
        if not changed:
            print("Корпус уже очищен.")
            return 0
        print("Будут очищены файлы:")
        for name, before, after in changed:
            print(f"  {name:32} {before} -> {after} символов")
        return 0

    if changed:
        print("Очищены файлы:")
        for name, before, after in changed:
            print(f"  {name:32} {before} -> {after} символов")
        write_sources(entries, docs_dir)
        print(f"Обновлён {docs_dir / 'SOURCES.md'}")
    else:
        print("Корпус уже очищен, SOURCES.md не менялся.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument(
        "--check",
        action="store_true",
        help="не менять файлы, только показать список",
    )
    args = parser.parse_args(argv)
    return clean(args.docs_dir, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
