"""Импорт нормативных документов с legalacts.ru в markdown-корпус docs/.

Скрипт скачивает только выбранные статьи (не весь кодекс), сохраняет исходные
HTML-страницы в кэш и собирает файлы формата:

    # Название документа
    <!-- source: URL -->
    ## Статья N. Название
    текст статьи

Запуск:
    python -m scripts.import_norm --all
    python -m scripts.import_norm gk-rf-1 zpp
    python -m scripts.import_norm --all --refresh

Повторный запуск использует кэш и не дёргает сайт без необходимости.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from app.rag import strip_navigation_lines

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "legalacts"

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36 "
    "DocsAnalyzer-corpus/1.0 (educational project)"
)
REQUEST_TIMEOUT = 40
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 529}
BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "tr",
    "br",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "blockquote",
    "table",
}


@dataclass(frozen=True)
class DocSpec:
    doc_id: str
    title: str
    toc_url: str
    articles: tuple[str, ...]
    filename: str
    source: str = "legalacts"
    url_template: str | None = None


DOCS: tuple[DocSpec, ...] = (
    DocSpec(
        "gk-rf-1",
        "Гражданский кодекс РФ. Часть первая",
        "https://legalacts.ru/kodeks/GK-RF-chast-1/",
        (
            "1", "2", "3", "9", "10", "11", "12", "15", "16", "309", "310",
            "314", "317.1", "328", "329", "330", "331", "332", "333", "393",
            "394", "395", "396", "397", "401", "404", "405", "406", "421",
            "422", "423", "424", "425", "426", "427", "428", "429", "430",
            "431", "432", "433", "434", "435", "445", "446", "450", "450.1",
            "451", "452", "453",
        ),
        "gk-rf-1.md",
    ),
    DocSpec(
        "gk-rf-2-postavka",
        "Гражданский кодекс РФ. Часть вторая. Поставка",
        "https://legalacts.ru/kodeks/GK-RF-chast-2/",
        tuple(str(n) for n in range(506, 525)),
        "gk-rf-2-postavka.md",
    ),
    DocSpec(
        "gk-rf-2-podryad-uslugi",
        "Гражданский кодекс РФ. Часть вторая. Подряд и услуги",
        "https://legalacts.ru/kodeks/GK-RF-chast-2/",
        tuple(str(n) for n in range(702, 730)) + tuple(str(n) for n in range(779, 784)),
        "gk-rf-2-podryad-uslugi.md",
    ),
    DocSpec(
        "14-fz-ooo",
        "Федеральный закон от 08.02.1998 N 14-ФЗ «Об обществах с ограниченной ответственностью»",
        "https://legalacts.ru/doc/14_FZ-ob-obwestvah-s-ogranichennoj-otvetstvennostju/",
        (
            "1", "2", "3", "7", "8", "9", "10", "32", "33", "34", "35", "36",
            "37", "38", "39", "40", "43", "44", "45", "46", "47", "48", "50",
        ),
        "14-fz-ooo.md",
    ),
    DocSpec(
        "44-fz-zakupki",
        "Федеральный закон от 05.04.2013 N 44-ФЗ «О контрактной системе»",
        "https://legalacts.ru/doc/44_FZ-o-kontraktnoj-sisteme/",
        (
            "2", "3", "5", "12", "22", "23", "24", "30", "31", "32", "33",
            "34", "37", "40", "41", "42", "43", "44", "45", "46", "47", "48",
            "51", "60", "70", "72", "73", "94", "95", "96",
            "101", "104",
        ),
        "44-fz-zakupki.md",
    ),
    DocSpec(
        "223-fz-zakupki",
        "Федеральный закон от 18.07.2011 N 223-ФЗ «О закупках товаров, работ, услуг»",
        "https://legalacts.ru/doc/223_FZ-o-zakupkah-tovarov_-rabot_-uslug-otdelnymi-vidami-juridicheskih-lic/",
        tuple(str(n) for n in range(1, 9)),
        "223-fz-zakupki.md",
    ),
    DocSpec(
        "nk-rf-1",
        "Налоговый кодекс РФ. Часть первая",
        "https://legalacts.ru/kodeks/NK-RF-chast-1/",
        ("3", "20", "40", "54.1", "105.3"),
        "nk-rf-1.md",
    ),
    DocSpec(
        "nk-rf-2",
        "Налоговый кодекс РФ. Часть вторая. НДС и налог на прибыль",
        "",
        (
            "146", "149", "168", "169", "171", "172", "247", "252", "265",
            "269", "270", "271",
        ),
        "nk-rf-2.md",
        source="zakonrf",
        url_template="https://www.zakonrf.info/nk/{article}/",
    ),
    DocSpec(
        "152-fz-pd",
        "Федеральный закон от 27.07.2006 N 152-ФЗ «О персональных данных»",
        "https://legalacts.ru/doc/152_FZ-o-personalnyh-dannyh/",
        (
            "1", "2", "3", "5", "6", "7", "9", "12", "18", "18.1", "19",
            "21", "22", "24",
        ),
        "152-fz-pd.md",
    ),
    DocSpec(
        "zpp",
        "Закон РФ от 07.02.1992 N 2300-1 «О защите прав потребителей»",
        "https://legalacts.ru/doc/ZZPP/",
        (
            "1", "4", "5", "7", "8", "9", "10", "12", "13", "14", "15",
            "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26",
            "27", "28", "29", "30", "31", "32",
        ),
        "zpp.md",
    ),
    DocSpec(
        "135-fz-konkurenciya",
        "Федеральный закон от 26.07.2006 N 135-ФЗ «О защите конкуренции»",
        "https://legalacts.ru/doc/FZ-o-zawite-konkurencii/",
        ("10", "11", "17.1"),
        "135-fz-konkurenciya.md",
    ),
    DocSpec(
        "38-fz-reklama",
        "Федеральный закон от 13.03.2006 N 38-ФЗ «О рекламе»",
        "https://legalacts.ru/doc/federalnyi-zakon-ot-13032006-n-38-fz-o/",
        (
            "3", "4", "5", "8", "9", "16", "18", "19", "21", "24", "38",
        ),
        "38-fz-reklama.md",
    ),
    DocSpec(
        "402-fz-buhuchet",
        "Федеральный закон от 06.12.2011 N 402-ФЗ «О бухгалтерском учёте»",
        "https://legalacts.ru/doc/402_FZ-o-buhgalterskom-uchete/",
        (
            "1", "2", "3", "5", "6", "7", "9", "10", "13", "14", "15", "16",
            "17", "18", "19", "20", "21",
        ),
        "402-fz-buhuchet.md",
    ),
)

DOC_BY_ID = {doc.doc_id: doc for doc in DOCS}


class _ArticleTextParser(HTMLParser):
    """Достаёт текст из div с заданным классом, сохраняя границы абзацев.

    skip_classes — префиксы классов, содержимое которых нужно выбросить
    (например, всплывающие пояснения на zakonrf.info).
    """

    def __init__(self, target_class: str, skip_classes: tuple[str, ...] = ()):
        super().__init__(convert_charrefs=True)
        self.target_class = target_class
        self.skip_classes = tuple(skip_classes)
        self.capturing = False
        self.skip_level = 0
        self.div_count = 0
        self.stack: list[tuple[str, bool]] = []
        self.parts: list[str] = []

    def _classes(self, attrs: list[tuple[str, str | None]]) -> list[str]:
        return (dict(attrs).get("class") or "").split()

    def _should_skip(self, tag: str, classes: list[str]) -> bool:
        if tag in ("script", "style"):
            return True
        return any(
            cls == prefix or cls.startswith(prefix + "_")
            for cls in classes
            for prefix in self.skip_classes
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        classes = self._classes(attrs)
        if not self.capturing:
            if tag == "div" and self.target_class in classes:
                self.capturing = True
                self.skip_level = 0
                self.div_count = 1
                self.stack = []
            return
        if tag in ("br", "img", "hr", "input", "meta", "link"):
            if self.skip_level == 0:
                self.parts.append("\n")
            return
        if tag == "div":
            self.div_count += 1
        skipped = self.skip_level > 0 or self._should_skip(tag, classes)
        self.stack.append((tag, skipped))
        if skipped:
            self.skip_level += 1
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if self.capturing and self.skip_level == 0 and tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if not self.capturing:
            return
        if tag in ("br", "img", "hr", "input", "meta", "link"):
            return
        if tag == "div":
            self.div_count -= 1
        matched = False
        while self.stack:
            current, skipped = self.stack.pop()
            if skipped:
                self.skip_level = max(0, self.skip_level - 1)
            if current == tag:
                matched = True
                break
        if self.div_count <= 0:
            self.capturing = False
            return
        if matched and self.skip_level == 0 and tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.capturing and self.skip_level == 0:
            self.parts.append(data)


def _cache_path(cache_dir: Path, url: str) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.html"


def fetch(url: str, cache_dir: Path, *, refresh: bool = False) -> str:
    """Скачивает страницу с кэшем и повторами для временных ошибок."""
    path = _cache_path(cache_dir, url)
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8", errors="replace")
    cache_dir.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                text = response.read().decode("utf-8", errors="replace")
            path.write_text(text, encoding="utf-8")
            time.sleep(0.15)
            return text
        except HTTPError as exc:
            last_error = exc
            if exc.code not in RETRYABLE_STATUS:
                break
            time.sleep(1.5 * (attempt + 1))
        except (URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Не удалось скачать {url}: {last_error}")


def _clean_inline(html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
    )
    return re.sub(r"\s+", " ", text).strip()


def parse_toc(html: str, toc_url: str) -> dict[str, tuple[str, str]]:
    """Возвращает номер статьи -> (url, подпись из оглавления)."""
    base_path = urlparse(toc_url).path
    found: dict[str, tuple[str, str]] = {}
    for href, label in re.findall(
        r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, re.S | re.I
    ):
        if not re.search(r"/statja-[\d.]+/?$", href):
            continue
        absolute = urljoin(toc_url, href)
        if not urlparse(absolute).path.startswith(base_path):
            continue
        number_match = re.search(r"/statja-([\d.]+)/?$", href)
        if not number_match:
            continue
        number = number_match.group(1).rstrip(".")
        found.setdefault(number, (absolute, _clean_inline(label)))
    return found


def _normalize_text(parts: list[str]) -> str:
    raw = "".join(parts)
    raw = raw.replace("\r", "").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_article(html: str) -> tuple[str, str]:
    """Возвращает (заголовок, текст) статьи с legalacts.ru."""
    title_match = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S | re.I)
    title = _clean_inline(title_match.group(1)) if title_match else ""
    parser = _ArticleTextParser("main-center-block-article-text")
    parser.feed(html)
    return title, _normalize_text(parser.parts)


def parse_article_zakonrf(html: str) -> tuple[str, str]:
    """Возвращает (заголовок, текст) статьи с zakonrf.info без врезок-пояснений."""
    title_match = re.search(
        r'<h1[^>]*class="[^"]*law-element__h1[^"]*"[^>]*>(.*?)</h1>',
        html,
        re.S | re.I,
    )
    title = _clean_inline(title_match.group(1)) if title_match else ""
    title = re.sub(r"\s*\(действующая редакция\)\s*$", "", title)
    parser = _ArticleTextParser("law-element__body", skip_classes=("insertion",))
    parser.feed(html)
    return title, _normalize_text(parser.parts)


def _article_number_from_title(title: str) -> str | None:
    match = re.match(r"Статья\s+([\d.]+)", title)
    return match.group(1).rstrip(".") if match else None


def build_document(
    spec: DocSpec,
    *,
    cache_dir: Path,
    refresh: bool = False,
    workers: int = 4,
) -> tuple[str, int]:
    if spec.url_template:
        targets = [
            (number, spec.url_template.format(article=number))
            for number in spec.articles
        ]
    else:
        toc_html = fetch(spec.toc_url, cache_dir, refresh=refresh)
        toc = parse_toc(toc_html, spec.toc_url)
        missing = [number for number in spec.articles if number not in toc]
        if missing:
            print(f"  [warn] {spec.doc_id}: не найдены статьи {missing}")
        targets = [
            (number, toc[number][0])
            for number in spec.articles
            if number in toc
        ]
    if not targets:
        raise RuntimeError(f"{spec.doc_id}: в оглавлении не найдено ни одной статьи")

    def load(number: str, url: str) -> tuple[str, str, str]:
        html = fetch(url, cache_dir, refresh=refresh)
        if spec.source == "zakonrf":
            title, text = parse_article_zakonrf(html)
        else:
            title, text = parse_article(html)
        actual = _article_number_from_title(title)
        if actual and actual != number:
            raise RuntimeError(
                f"{spec.doc_id}: ожидали статью {number}, получили {actual} ({url})"
            )
        if not text:
            raise RuntimeError(f"{spec.doc_id}: пустой текст статьи {number} ({url})")
        return number, title, text

    results: dict[str, tuple[str, str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(load, number, url): number for number, url in targets
        }
        for future in as_completed(futures):
            number, title, text = future.result()
            results[number] = (title, text)

    source_url = spec.toc_url or spec.url_template.format(
        article=spec.articles[0]
    )
    header = [
        f"# {spec.title}",
        "",
        f"<!-- source: {source_url} -->",
        f"<!-- imported_at: {date.today().isoformat()} -->",
        f"<!-- articles: {len(results)} -->",
        "",
    ]
    body: list[str] = []
    for number in spec.articles:
        if number not in results:
            continue
        title, text = results[number]
        body += [f"## {title}", "", text, ""]
    content = strip_navigation_lines("\n".join(header + body)) + "\n"
    return content, len(results)


def write_sources(entries: list[dict], docs_dir: Path) -> None:
    lines = [
        "# Источники корпуса RAG",
        "",
        "Корпус собран из открытых текстов, опубликованных на legalacts.ru "
        "(ЮИС Легалакт) и zakonrf.info. Это агрегаторы, а не официальные "
        "публикаторы: перед юридическим использованием сверяйте редакцию с "
        "официальным источником. Для каждой статьи указана ссылка на документ "
        "в оглавлении; конкретные статьи сохранены в `docs/*.md`.",
        "",
        f"Дата сборки: {date.today().isoformat()}.",
        "",
        "| Файл | Документ | Статей | Символов | Оценка страниц | Источник |",
        "|---|---|---:|---:|---:|---|",
    ]
    for entry in entries:
        pages = max(1, round(entry["chars"] / 1800))
        lines.append(
            f"| `{entry['filename']}` | {entry['title']} | {entry['articles']} | "
            f"{entry['chars']} | ~{pages} | [открыть]({entry['source']}) |"
        )
    lines += [
        "",
        "## Как обновить корпус",
        "",
        "```bash",
        "python -m scripts.import_norm --all --refresh",
        "python -m scripts.validate_corpus",
        "```",
        "",
        "Исходные HTML-страницы кэшируются в `.cache/legalacts/` (в git не попадает). "
        "При повторном запуске без `--refresh` скачивание не выполняется.",
        "",
    ]
    (docs_dir / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doc_ids", nargs="*", help="идентификаторы документов")
    parser.add_argument("--all", action="store_true", help="импортировать все")
    parser.add_argument("--refresh", action="store_true", help="игнорировать кэш")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args(argv)

    if not args.all and not args.doc_ids:
        print("Доступные документы:")
        for spec in DOCS:
            print(f"  {spec.doc_id:24} {spec.title}")
        return 0

    selected = DOCS if args.all else tuple(
        DOC_BY_ID[doc_id] for doc_id in args.doc_ids if doc_id in DOC_BY_ID
    )
    unknown = [doc_id for doc_id in args.doc_ids if doc_id not in DOC_BY_ID]
    if unknown:
        print(f"Неизвестные документы: {unknown}", file=sys.stderr)
        return 2
    if not selected:
        print("Нечего импортировать", file=sys.stderr)
        return 2

    args.docs_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    for spec in selected:
        print(f"Импорт: {spec.doc_id} — {spec.title}")
        content, count = build_document(
            spec,
            cache_dir=args.cache_dir,
            refresh=args.refresh,
            workers=args.workers,
        )
        target = args.docs_dir / spec.filename
        target.write_text(content, encoding="utf-8")
        entries.append(
            {
                "filename": spec.filename,
                "title": spec.title,
                "articles": count,
                "chars": len(content),
                "source": spec.toc_url
                or spec.url_template.format(article=spec.articles[0]),
            }
        )
        print(f"  сохранено статей: {count}, символов: {len(content)}")

    write_sources(entries, args.docs_dir)
    print(f"Готово: {len(entries)} документов в {args.docs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
