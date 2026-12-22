"""RAG по корпусу нормативных документов: загрузка, чанкинг и поиск."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.config import DOC_EMBEDDING_MODEL, QUERY_EMBEDDING_MODEL

# Необязательный маркер страницы внутри секции: <!-- page: 12 -->
PAGE_MARKER = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)

# Максимальный размер одного чанка в символах. Длинные статьи режутся по абзацам,
# чтобы поиск возвращал компактные фрагменты, а не целиком статью на 20 тысяч знаков.
MAX_CHUNK_CHARS = 2000

# Навигационные ссылки на соседние статьи в выдаче legalacts.ru выглядят как
# "< Статья 505..." и ">Статья 507...". Они не являются текстом нормы и мешают
# цитированию: модель может сослаться на статью, которой нет в корпусе.
_NAV_LINE_RE = re.compile(r"^\s*[<>]\s*Статья\b.*$", re.MULTILINE)
# Служебные ссылки на редакции ("N 51-ФЗ"), которые тоже попадают в текст статьи.
_AMENDMENT_LINE_RE = re.compile(r"^\s*N\s+\d+(?:-\d+)?-ФЗ\s*$", re.MULTILINE)
_REPEALED_RE = re.compile(r"^\s*Утратил[аи]?\s+силу\.?\s*$", re.IGNORECASE)
# Основы короче этого значения не режем: иначе "пеня" и "пени" превратятся
# в слишком общий ключ, который совпадёт с началом других слов.
_MIN_STEM_LEN = 3


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class NormChunk:
    doc_id: str
    doc_title: str
    section: str
    page: int | None
    text: str


def _extract_title(text: str) -> str | None:
    match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def _split_sections(text: str) -> list[str]:
    body = re.sub(r"^#\s+.*\n", "", text, count=1)
    parts = re.split(r"\n(?=## )", body)
    # Всё до первого ## (служебные комментарии, источник, преамбула) в индекс не попадает.
    return [p.strip() for p in parts if p.strip().startswith("## ")]


def _hard_split(text: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    while len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def _split_long_section(
    section: str, max_chars: int = MAX_CHUNK_CHARS
) -> list[str]:
    """Режет длинную статью по абзацам, сохраняя заголовок в каждом чанке."""
    if max_chars <= 0:
        raise ValueError("max_chars должен быть положительным")
    if len(section) <= max_chars:
        return [section]
    lines = section.splitlines()
    heading = lines[0].strip()
    body = "\n".join(lines[1:]).strip()
    if not body:
        return [section]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for piece in _hard_split(paragraph, max_chars - len(heading) - 4):
            if current and size + len(piece) + 2 > max_chars - len(heading) - 4:
                chunks.append(heading + "\n\n" + "\n\n".join(current))
                current = []
                size = 0
            current.append(piece)
            size += len(piece) + 2
    if current:
        chunks.append(heading + "\n\n" + "\n\n".join(current))
    return chunks


def _section_title(section: str) -> str:
    return section.splitlines()[0].strip().removeprefix("## ").strip()


def _section_page(section: str) -> int | None:
    match = PAGE_MARKER.search(section)
    return int(match.group(1)) if match else None


def strip_navigation_lines(text: str) -> str:
    """Убирает навигацию по соседним статьям и служебные ссылки на редакции."""
    text = _NAV_LINE_RE.sub("", text)
    text = _AMENDMENT_LINE_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _section_body(section: str) -> str:
    """Текст секции без заголовка и маркера страницы."""
    lines = section.splitlines()
    body = "\n".join(lines[1:]) if lines else ""
    return PAGE_MARKER.sub("", body).strip()


def _is_substantive(section: str) -> bool:
    """Отбрасывает пустые фрагменты и статьи, утратившие силу."""
    title = _section_title(section).lower()
    if "утратил" in title and "силу" in title:
        return False
    body = _section_body(section)
    if not body or _REPEALED_RE.fullmatch(body):
        return False
    return bool(re.search(r"[A-Za-zА-Яа-я]", body))


def _is_corpus_file(path: Path) -> bool:
    return path.suffix.lower() == ".md" and not (
        path.name.lower().startswith(("readme", "sources"))
        or path.name.startswith("_")
    )


def load_norm_documents(docs_dir: Path) -> list[NormChunk]:
    """Читает markdown-документы корпуса и режет их по заголовкам ## (статьям)."""
    chunks: list[NormChunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        if not _is_corpus_file(path):
            continue
        text = strip_navigation_lines(path.read_text(encoding="utf-8"))
        doc_title = _extract_title(text) or path.stem
        for i, section in enumerate(_split_sections(text)):
            if not _is_substantive(section):
                continue
            for j, part in enumerate(_split_long_section(section)):
                if not _is_substantive(part):
                    continue
                suffix = "" if j == 0 else f"-{j}"
                chunks.append(
                    NormChunk(
                        doc_id=f"{path.stem}#{i}{suffix}",
                        doc_title=doc_title,
                        section=_section_title(part),
                        page=_section_page(part),
                        text=part,
                    )
                )
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if (
        len(a) != len(b)
        or not a
        or not all(type(x) in (int, float) and math.isfinite(x) for x in [*a, *b])
    ):
        raise ValueError("Нужны конечные векторы одной ненулевой размерности")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


_WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

# Основы, которые чаще всего встречаются в договорах и нормативке. Список
# отсортирован по длине: сначала отрезаем самые длинные окончания.
_RU_ENDINGS = tuple(
    sorted(
        {
            "ившись", "ывшись", "вшись", "ивший", "ывший", "ующий", "ающий",
            "ившие", "ывшие", "иями", "ями", "ами", "ией", "иям", "ием", "иях",
            "ение", "ения", "ению", "ением", "ении", "ений",
            "ость", "ости", "остью", "остей",
            "ство", "ства", "ству", "ством", "стве", "ств",
            "ция", "ции", "цию", "цией", "ций",
            "ого", "его", "ому", "ему", "ыми", "ими", "ых", "их", "ый", "ий",
            "ой", "ая", "яя", "ое", "ее", "ие", "ые", "ую", "юю", "ою", "ею",
            "ов", "ев", "ам", "ям", "ом", "ем", "ах", "ях", "ия", "ию", "ии",
            "ей", "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
        },
        key=len,
        reverse=True,
    )
)


@lru_cache(maxsize=50_000)
def _stem_token(token: str) -> str:
    """Грубая основа слова: отрезает самое длинное подходящее окончание.

    Полноценная лемматизация здесь не нужна: для поиска достаточно, чтобы
    "неустойка", "неустойки" и "неустойкой" давали один и тот же ключ. Основу
    не укорачиваем до общего префикса, иначе "предоплата" и "предоставить"
    склеятся в один токен.
    """
    token = token.lower().replace("ё", "е")
    if len(token) <= _MIN_STEM_LEN or token.isdigit():
        return token
    for ending in _RU_ENDINGS:
        if token.endswith(ending) and len(token) - len(ending) >= _MIN_STEM_LEN:
            return token[: -len(ending)]
    return token


def _tokenize(text: str) -> list[str]:
    return [_stem_token(word) for word in _WORD_RE.findall(text)]


def build_vocabulary(texts: list[str]) -> list[str]:
    vocab: set[str] = set()
    for t in texts:
        vocab.update(_tokenize(t))
    return sorted(vocab)


def _build_idf(counts_list: list[Counter]) -> dict[str, float]:
    """Сглаженный IDF: редкие для корпуса слова получают больший вес."""
    total = len(counts_list)
    if total == 0:
        return {}
    document_frequency: Counter = Counter()
    for counts in counts_list:
        document_frequency.update(counts.keys())
    return {
        token: math.log((total + 1) / (frequency + 1)) + 1.0
        for token, frequency in document_frequency.items()
    }


class WordOverlapEmbedder:
    """Лексический эмбеддер без внешних зависимостей (TF-IDF)."""

    def __init__(self, vocabulary: list[str], *, idf: dict[str, float] | None = None):
        self._vocab = vocabulary
        self._idf = idf or {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            counts = Counter(_tokenize(text))
            vectors.append(
                [
                    float(counts.get(word, 0) * self._idf.get(word, 1.0))
                    for word in self._vocab
                ]
            )
        return vectors


def build_word_overlap_embedder(chunks: list[NormChunk]) -> WordOverlapEmbedder:
    counts_list = [Counter(_tokenize(c.text)) for c in chunks]
    vocab = sorted({token for counts in counts_list for token in counts})
    return WordOverlapEmbedder(vocab, idf=_build_idf(counts_list))


class WordOverlapIndex:
    """Разреженный лексический индекс: TF-IDF-косинус по обратному индексу.

    В отличие от WordOverlapEmbedder не строит плотные векторы размером со весь
    словарь, поэтому поиск по корпусу на сотни тысяч слов занимает миллисекунды.
    """

    def __init__(self, chunks: list[NormChunk]):
        self.chunks = list(chunks)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._norms: list[float] = []
        counts_list = [Counter(_tokenize(chunk.text)) for chunk in self.chunks]
        self._idf = _build_idf(counts_list)
        for index, counts in enumerate(counts_list):
            weighted = {
                token: tf * self._idf.get(token, 1.0)
                for token, tf in counts.items()
            }
            self._norms.append(math.sqrt(sum(value * value for value in weighted.values())))
            for token, tf in counts.items():
                self._postings.setdefault(token, []).append((index, tf))

    def _scores(self, query: str) -> dict[int, float]:
        query_counts = Counter(_tokenize(query))
        query_weights = {
            token: tf * self._idf.get(token, 1.0)
            for token, tf in query_counts.items()
        }
        query_norm = math.sqrt(sum(value * value for value in query_weights.values()))
        if query_norm == 0.0:
            return {}
        dot: dict[int, float] = {}
        for token, query_weight in query_weights.items():
            idf = self._idf.get(token, 1.0)
            for index, chunk_tf in self._postings.get(token, ()):
                dot[index] = dot.get(index, 0.0) + query_weight * chunk_tf * idf
        return {
            index: value / (query_norm * self._norms[index])
            for index, value in dot.items()
            if self._norms[index] > 0.0
        }

    def search_scored(
        self,
        query: str,
        top_k: int = 3,
        *,
        min_score: float = 0.0,
        max_per_doc: int | None = None,
        max_per_article: int | None = None,
    ) -> list[tuple[NormChunk, float]]:
        _validate_search_args(top_k, min_score, max_per_doc, max_per_article)
        scored = [
            (self.chunks[index], score)
            for index, score in self._scores(query).items()
        ]
        return _rank_scored(
            scored, top_k, min_score, max_per_doc, max_per_article
        )

    def search_many_scored(
        self,
        queries: list[str],
        top_k: int = 8,
        *,
        min_score: float = 0.0,
        max_per_doc: int | None = None,
        max_per_article: int | None = None,
        weights: list[float] | None = None,
    ) -> list[tuple[NormChunk, float]]:
        _validate_search_args(top_k, min_score, max_per_doc, max_per_article)
        if weights is not None:
            _validate_query_weights(queries, weights)
        best: dict[str, tuple[NormChunk, float]] = {}
        fused: dict[str, float] = {}
        for position, query in enumerate(queries):
            if not isinstance(query, str) or not query.strip():
                continue
            weight = 1.0 if weights is None else weights[position]
            for index, score in self._scores(query.strip()).items():
                chunk = self.chunks[index]
                if weights is None:
                    previous = best.get(chunk.doc_id)
                    if previous is None or score > previous[1]:
                        best[chunk.doc_id] = (chunk, score)
                else:
                    # Взвешенная сумма квадратов: совпадение с несколькими
                    # тематическими запросами усиливает фрагмент, а не теряется
                    # при выборе только максимума.
                    best.setdefault(chunk.doc_id, (chunk, 0.0))
                    fused[chunk.doc_id] = fused.get(chunk.doc_id, 0.0) + (
                        score * weight
                    ) ** 2
        if weights is not None:
            scored = [
                (best[doc_id][0], math.sqrt(value))
                for doc_id, value in fused.items()
            ]
            return _rank_scored(scored, top_k, min_score, max_per_doc, max_per_article)
        return _rank_scored(
            list(best.values()), top_k, min_score, max_per_doc, max_per_article
        )


def build_word_overlap_index(chunks: list[NormChunk]) -> WordOverlapIndex:
    return WordOverlapIndex(chunks)


class YandexEmbedder:
    """Эмбеддинги Yandex Foundation Models (опциональный семантический поиск)."""

    def __init__(
        self,
        client,
        *,
        doc_model: str = DOC_EMBEDDING_MODEL,
        query_model: str = QUERY_EMBEDDING_MODEL,
    ):
        self._client = client
        self._doc_model = doc_model
        self._query_model = query_model

    @lru_cache(maxsize=256)
    def _embed_one(self, text: str, model: str) -> list[float]:
        response = self._client.embeddings.create(
            input=text, model=model, dimensions=256, encoding_format="float"
        )
        return response.data[0].embedding

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t, self._doc_model) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text, self._query_model)


def _query_vector(embedder: Embedder, query: str) -> list[float]:
    if hasattr(embedder, "embed_query"):
        return embedder.embed_query(query)
    return embedder.embed([query])[0]


def _validate_search_args(
    top_k: int,
    min_score: float,
    max_per_doc: int | None,
    max_per_article: int | None = None,
) -> None:
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k должен быть положительным целым")
    if not isinstance(min_score, (int, float)) or not math.isfinite(min_score):
        raise ValueError("min_score должен быть конечным числом")
    if max_per_doc is not None and (
        type(max_per_doc) is not int or max_per_doc <= 0
    ):
        raise ValueError("max_per_doc должен быть положительным целым или None")
    if max_per_article is not None and (
        type(max_per_article) is not int or max_per_article <= 0
    ):
        raise ValueError(
            "max_per_article должен быть положительным целым или None"
        )


def _validate_query_weights(
    queries: list[str], weights: list[float]
) -> None:
    if len(weights) != len(queries):
        raise ValueError("Число весов запросов должно совпадать с числом запросов")
    if any(
        not isinstance(weight, (int, float))
        or isinstance(weight, bool)
        or not math.isfinite(weight)
        or weight <= 0
        for weight in weights
    ):
        raise ValueError("Веса запросов должны быть положительными конечными числами")


def _rank_scored(
    scored: list[tuple[NormChunk, float]],
    top_k: int,
    min_score: float,
    max_per_doc: int | None,
    max_per_article: int | None = None,
) -> list[tuple[NormChunk, float]]:
    scored.sort(key=lambda pair: pair[1], reverse=True)
    result: list[tuple[NormChunk, float]] = []
    per_doc: dict[str, int] = {}
    per_article: dict[tuple[str, str], int] = {}
    for chunk, score in scored:
        if score <= 0 or score < min_score:
            continue
        article = (chunk.doc_title, chunk.section)
        if max_per_doc is not None and per_doc.get(chunk.doc_title, 0) >= max_per_doc:
            continue
        if (
            max_per_article is not None
            and per_article.get(article, 0) >= max_per_article
        ):
            continue
        result.append((chunk, score))
        per_doc[chunk.doc_title] = per_doc.get(chunk.doc_title, 0) + 1
        per_article[article] = per_article.get(article, 0) + 1
        if len(result) >= top_k:
            break
    return result


def _check_index_corpus(index: WordOverlapIndex, chunks: list[NormChunk]) -> None:
    if index.chunks is not chunks and index.chunks != chunks:
        raise ValueError("Индекс построен по другому корпусу фрагментов")


def search_norms_scored(
    query: str,
    chunks: list[NormChunk],
    embedder: Embedder | WordOverlapIndex,
    top_k: int = 3,
    *,
    min_score: float = 0.0,
    max_per_doc: int | None = None,
    max_per_article: int | None = None,
) -> list[tuple[NormChunk, float]]:
    """Возвращает top_k фрагментов с оценкой релевантности.

    min_score отсекает слабые совпадения (для честного ответа «данных нет»),
    max_per_doc не даёт одному документу занять всю выдачу, а max_per_article
    ограничивает число фрагментов одной длинной статьи.
    """
    _validate_search_args(top_k, min_score, max_per_doc, max_per_article)
    if not chunks:
        return []
    if isinstance(embedder, WordOverlapIndex):
        _check_index_corpus(embedder, chunks)
        return embedder.search_scored(
            query,
            top_k,
            min_score=min_score,
            max_per_doc=max_per_doc,
            max_per_article=max_per_article,
        )
    chunk_vectors = embedder.embed([c.text for c in chunks])
    if len(chunk_vectors) != len(chunks):
        raise ValueError("Число векторов отличается от числа фрагментов")
    query_vector = _query_vector(embedder, query)
    scored = [
        (chunk, cosine_similarity(query_vector, vec))
        for chunk, vec in zip(chunks, chunk_vectors)
    ]
    return _rank_scored(
        scored, top_k, min_score, max_per_doc, max_per_article
    )


def search_norms(
    query: str,
    chunks: list[NormChunk],
    embedder: Embedder | WordOverlapIndex,
    top_k: int = 3,
    *,
    min_score: float = 0.0,
    max_per_doc: int | None = None,
    max_per_article: int | None = None,
) -> list[NormChunk]:
    """Возвращает top_k релевантных фрагментов; пустой список, если совпадений нет."""
    return [
        chunk
        for chunk, _ in search_norms_scored(
            query,
            chunks,
            embedder,
            top_k,
            min_score=min_score,
            max_per_doc=max_per_doc,
            max_per_article=max_per_article,
        )
    ]


def search_norms_many(
    queries: list[str],
    chunks: list[NormChunk],
    embedder: Embedder | WordOverlapIndex,
    top_k: int = 8,
    *,
    min_score: float = 0.0,
    max_per_doc: int | None = None,
    max_per_article: int | None = None,
    weights: list[float] | None = None,
    with_scores: bool = False,
):
    """Ищет по нескольким запросам сразу и объединяет результаты без дублей.

    Для WordOverlapIndex используется обратный индекс: считаются только
    фрагменты, где встречаются слова запроса. Для внешних эмбеддеров векторы
    корпуса считаются один раз. Без ``weights`` остаётся лучшая оценка; с
    весами оценки нескольких запросов суммируются как евклидова норма
    (взвешенная сумма квадратов), чтобы тематические совпадения усиливали
    друг друга.
    """
    _validate_search_args(top_k, min_score, max_per_doc, max_per_article)
    if weights is not None:
        _validate_query_weights(queries, weights)
    if not chunks or not queries:
        return []
    if isinstance(embedder, WordOverlapIndex):
        _check_index_corpus(embedder, chunks)
        result = embedder.search_many_scored(
            queries,
            top_k,
            min_score=min_score,
            max_per_doc=max_per_doc,
            max_per_article=max_per_article,
            weights=weights,
        )
        return result if with_scores else [chunk for chunk, _ in result]
    chunk_vectors = embedder.embed([c.text for c in chunks])
    if len(chunk_vectors) != len(chunks):
        raise ValueError("Число векторов отличается от числа фрагментов")
    best: dict[str, tuple[NormChunk, float]] = {}
    fused: dict[str, float] = {}
    for position, query in enumerate(queries):
        if not isinstance(query, str) or not query.strip():
            continue
        weight = 1.0 if weights is None else weights[position]
        query_vector = _query_vector(embedder, query.strip())
        for chunk, vec in zip(chunks, chunk_vectors):
            score = cosine_similarity(query_vector, vec)
            if weights is None:
                previous = best.get(chunk.doc_id)
                if previous is None or score > previous[1]:
                    best[chunk.doc_id] = (chunk, score)
            else:
                best.setdefault(chunk.doc_id, (chunk, 0.0))
                fused[chunk.doc_id] = fused.get(chunk.doc_id, 0.0) + (
                    score * weight
                ) ** 2
    if weights is not None:
        scored = [
            (best[doc_id][0], math.sqrt(value))
            for doc_id, value in fused.items()
        ]
    else:
        scored = list(best.values())
    result = _rank_scored(
        scored, top_k, min_score, max_per_doc, max_per_article
    )
    return result if with_scores else [chunk for chunk, _ in result]


# Темы, по которым имеет смысл искать нормативку в тексте договора.
# Запросы короткие: так лексический поиск не размывается служебными словами.
# Для каждой темы заданы маркеры в тексте и взвешенные расширения: несколько
# близких юридических формулировок повышают шанс найти нужную статью, даже
# если в договоре использованы другие слова («предоплата», «стоимость»,
# «одностороннее изменение»).
_TOPIC_DEFS: tuple[
    tuple[str, tuple[str, ...], tuple[str, ...], tuple[tuple[str, float], ...]], ...
] = (
    (
        "поставка товар",
        ("постав",),
        (),
        (
            ("поставка товар", 1.0),
            ("договор поставки", 0.9),
            ("периоды поставки товаров", 0.8),
            ("расчеты за поставляемые товары", 0.85),
            ("принятие товаров покупателем", 0.75),
            ("выборка товаров", 0.6),
            ("неустойка за недопоставку или просрочку поставки товаров", 0.75),
            ("односторонний отказ от исполнения договора поставки", 0.85),
            ("последствия поставки товаров ненадлежащего качества", 0.75),
        ),
    ),
    (
        "подряд работы",
        ("подряд", "работ"),
        (),
        (
            ("подряд работы", 1.0),
            ("договор подряда", 0.9),
            ("приемка заказчиком работы", 0.75),
            ("порядок оплаты работы", 0.8),
            ("качество работы гарантия", 0.75),
            ("сроки выполнения работы", 0.7),
        ),
    ),
    (
        "услуги оказание",
        ("услуг", "оказан"),
        (),
        (
            ("услуги оказание", 1.0),
            ("возмездное оказание услуг", 0.9),
            ("оплата услуг", 0.7),
            ("односторонний отказ от исполнения договора возмездного оказания услуг", 0.7),
        ),
    ),
    (
        "аренда имущество",
        ("аренд", "наем", "найм"),
        (),
        (
            ("аренда имущество", 1.0),
            ("договор аренды", 0.9),
        ),
    ),
    (
        "купля-продажа товар",
        ("купл", "продаж", "продав"),
        (),
        (
            ("купля-продажа товар", 1.0),
            ("договор купли-продажи", 0.9),
        ),
    ),
    (
        "неустойка штраф пени",
        ("неустойк", "штраф", "пен", "просрочк"),
        (),
        (
            ("неустойка штраф пени", 1.0),
            ("понятие неустойки", 0.85),
            ("форма соглашения о неустойке", 0.6),
            ("законная неустойка", 0.6),
            ("уменьшение неустойки несоразмерность", 0.8),
            ("убытки и неустойка", 0.7),
            ("неустойка за недопоставку или просрочку поставки товаров", 0.75),
        ),
    ),
    (
        "оплата аванс предоплата расчет",
        ("оплат", "предоплат", "аванс", "расчет", "платеж", "стоимост"),
        (),
        (
            ("оплата аванс предоплата расчет", 1.0),
            ("предварительная оплата товара", 0.85),
            ("расчеты за поставляемые товары", 0.8),
            ("встречное исполнение обязательства", 0.7),
            ("порядок оплаты работы", 0.6),
            ("ответственность за неисполнение денежного обязательства", 0.55),
            ("срок исполнения обязательства", 0.6),
            ("проценты по денежному обязательству", 0.55),
        ),
    ),
    (
        "ответственность убытки возмещение",
        ("ответственност", "убыт", "возмещен"),
        (),
        (
            ("ответственность убытки возмещение", 0.8),
            ("возмещение убытков", 0.85),
            ("обязанность должника возместить убытки", 0.85),
            ("убытки и неустойка", 0.75),
            ("возмещение убытков упущенная выгода", 0.8),
            ("ответственность за неисполнение денежного обязательства", 0.65),
            ("ответственность и исполнение обязательства в натуре", 0.65),
        ),
    ),
    (
        "изменение цены договор",
        (),
        (
            r"(?:измен\w*|изменит\w*)[^.]{0,80}(?:цен|стоимост)",
            r"(?:цен|стоимост)\w*[^.]{0,80}(?:измен|изменит)",
        ),
        (
            ("изменение цены после заключения договора", 1.1),
            ("цена товара изменение цены", 0.9),
            ("цена договора", 0.65),
            ("одностороннее изменение условий обязательства", 0.7),
            ("свобода договора условия", 0.45),
            ("цена работы", 0.55),
        ),
    ),
    (
        "расторжение отказ от договора",
        ("расторж", "односторонн", "отказ от договора", "прекращени"),
        (),
        (
            ("расторжение отказ от договора", 0.8),
            ("недопустимость одностороннего отказа от исполнения обязательства", 0.9),
            ("одностороннее изменение условий обязательства", 0.85),
            ("основания изменения и расторжения договора", 0.85),
            ("порядок изменения и расторжения договора", 0.75),
            ("последствия изменения и расторжения договора", 0.65),
            ("односторонний отказ от исполнения договора поставки", 0.8),
            ("отказ от договора исполнения договора", 0.65),
        ),
    ),
    (
        "действие договора",
        (),
        (
            r"продлен|пролонг|автоматическ\w*[^.]{0,80}(?:продолж|возобнов)",
            r"срок\w*\s+действ|действ\w*\s+договор",
        ),
        (
            ("действие договора", 1.0),
            ("срок действия договора", 0.8),
            ("порядок изменения и расторжения договора", 0.5),
        ),
    ),
    (
        "подсудность споры претензия",
        ("подсуд", "арбитраж", "спор", "претенз"),
        (),
        (
            ("подсудность споры претензия", 0.8),
            ("судебная защита гражданских прав", 1.1),
            ("преддоговорные споры", 0.95),
            ("урегулирование разногласий при заключении договора поставки", 1.0),
            ("свобода договора", 0.45),
        ),
    ),
    (
        "сроки исполнения просрочка",
        ("срок", "просроч", "дата"),
        (),
        (
            ("сроки исполнения просрочка", 0.7),
            ("срок исполнения обязательства", 0.85),
            ("периоды поставки товаров", 0.8),
            ("просрочка должника", 0.75),
            ("сроки выполнения работы", 0.65),
        ),
    ),
    (
        "гарантийные обязательства качество",
        ("гарант", "качеств", "недостатк", "брак", "некомплект"),
        (),
        (
            ("гарантийные обязательства качество", 0.8),
            ("последствия поставки товаров ненадлежащего качества", 0.85),
            ("поставка товар ненадлежащего качества недостатки", 0.8),
            ("гарантия качества работы", 0.75),
            ("ответственность подрядчика за ненадлежащее качество работы", 0.7),
            ("качество товара", 0.7),
            ("сроки обнаружения ненадлежащего качества", 0.6),
        ),
    ),
    (
        "принятие товаров покупателем",
        ("принят", "приемк", "выборк", "недопостав"),
        (),
        (
            ("принятие товаров покупателем", 1.0),
            ("выборка товаров", 0.75),
            ("восполнение недопоставки товаров", 0.7),
            ("права покупателя в случае недопоставки товаров", 0.65),
            ("ответственное хранение товара не принятого покупателем", 0.65),
            ("приемка заказчиком работы", 0.7),
        ),
    ),
    (
        "уменьшение неустойки несоразмерность",
        ("неустойк", "штраф", "пен", "просрочк"),
        (),
        (
            ("уменьшение неустойки несоразмерность", 0.7),
            ("уменьшение неустойки", 0.85),
            ("несоразмерность неустойки последствиям нарушения", 0.8),
        ),
    ),
    (
        "персональные данные конфиденциальность",
        ("персональн", "конфиденц"),
        (),
        (
            ("персональные данные конфиденциальность", 1.0),
            ("конфиденциальность полученной сторонами информации", 0.7),
            ("согласие субъекта персональных данных", 0.55),
        ),
    ),
    (
        "налоги ндс счет-фактура",
        ("ндс", "налог", "счет-фактур"),
        (),
        (
            ("налоги ндс счет-фактура", 1.0),
            ("сумма налога счет-фактура", 0.7),
            ("налоговые вычеты", 0.5),
        ),
    ),
    (
        "закупки контракт тендер",
        ("закупк", "контракт", "тендер"),
        (),
        (
            ("закупки контракт тендер", 0.8),
            ("контракт закупки товаров работ услуг", 0.7),
            ("реестр недобросовестных поставщиков", 0.65),
        ),
    ),
    (
        "банкротство ликвидация",
        ("банкрот", "ликвидац", "несостоятельн"),
        (),
        (
            ("банкротство ликвидация", 0.8),
            ("ответственность общества", 0.55),
        ),
    ),
    (
        "крупная сделка заинтересованность",
        ("крупн", "заинтересованн"),
        (),
        (
            ("крупная сделка заинтересованность", 0.8),
            ("крупные сделки общества", 0.65),
            ("заинтересованность в совершении обществом сделки", 0.65),
        ),
    ),
    (
        "договор условия обязательства",
        ("договор", "соглашен", "контракт"),
        (),
        (
            ("договор условия обязательства", 0.45),
            ("свобода договора", 0.4),
            ("действие договора", 0.35),
            ("толкование договора", 0.35),
        ),
    ),
)


def _normalize_contract_text(contract_text: str) -> str:
    return (contract_text or "").lower().replace("ё", "е")


def _topic_matches(
    text: str, markers: tuple[str, ...], patterns: tuple[str, ...]
) -> bool:
    if any(marker in text for marker in markers):
        return True
    return any(re.search(pattern, text) for pattern in patterns)


def _active_topics(
    contract_text: str, max_queries: int
) -> list[tuple[tuple[str, float], ...]]:
    if type(max_queries) is not int or max_queries <= 0:
        raise ValueError("max_queries должен быть положительным целым")
    text = _normalize_contract_text(contract_text)
    active: list[tuple[tuple[str, float], ...]] = []
    for _query, markers, patterns, expansions in _TOPIC_DEFS:
        if not _topic_matches(text, markers, patterns):
            continue
        active.append(expansions)
        if len(active) >= max_queries:
            break
    return active


def build_queries(contract_text: str, max_queries: int = 8) -> list[str]:
    """Строит набор поисковых запросов по темам, найденным в договоре."""
    if type(max_queries) is not int or max_queries <= 0:
        raise ValueError("max_queries должен быть положительным целым")
    text = _normalize_contract_text(contract_text)
    queries: list[str] = []
    for query, markers, patterns, _expansions in _TOPIC_DEFS:
        if _topic_matches(text, markers, patterns):
            queries.append(query)
            if len(queries) >= max_queries:
                break
    return queries


def _build_weighted_queries(
    contract_text: str, max_queries: int = 8
) -> tuple[list[str], list[float]]:
    """Возвращает тематические запросы с весами без дублей для ранжирования."""
    active = _active_topics(contract_text, max_queries)
    queries: list[str] = []
    weights: list[float] = []
    positions: dict[str, int] = {}
    for expansions in active:
        for query, weight in expansions:
            existing = positions.get(query)
            if existing is not None:
                if weight > weights[existing]:
                    weights[existing] = weight
                continue
            positions[query] = len(queries)
            queries.append(query)
            weights.append(weight)
    return queries, weights


# Профильные документы для типов договора. Пустой кортеж означает, что
# соответствующих глав в корпусе нет: агент должен честно сказать об этом,
# а не подставлять общие нормы как профильные.
_CONTRACT_TYPE_COVERAGE: tuple[
    tuple[str, tuple[str, ...], tuple[str, ...]], ...
] = (
    ("поставка", ("постав",), ("gk-rf-2-postavka",)),
    ("подряд", ("подряд", "работ"), ("gk-rf-2-podryad-uslugi",)),
    ("услуги", ("услуг", "оказан"), ("gk-rf-2-podryad-uslugi",)),
    ("аренда", ("аренд", "наем", "найм"), ()),
    ("купля-продажа", ("купл", "продаж", "продав"), ()),
)


def missing_contract_types(
    contract_text: str, chunks: list[NormChunk]
) -> list[str]:
    """Возвращает типы договора, для которых в корпусе нет профильных норм."""
    text = (contract_text or "").lower().replace("ё", "е")
    doc_ids = {chunk.doc_id.split("#", 1)[0] for chunk in chunks}
    missing: list[str] = []
    for name, markers, docs in _CONTRACT_TYPE_COVERAGE:
        if not any(marker in text for marker in markers):
            continue
        if not any(doc in doc_ids for doc in docs):
            missing.append(name)
    return missing


def format_citation(chunk: NormChunk) -> str:
    """Единый формат ссылки на источник для отчётов и панели источников."""
    citation = f"{chunk.doc_title}, {chunk.section}"
    if chunk.page is not None:
        citation += f", стр. {chunk.page}"
    return f"Источник: {citation}"


def build_norm_context(
    contract_text: str,
    chunks: list[NormChunk],
    embedder: Embedder | WordOverlapIndex | None = None,
    *,
    top_k: int = 10,
    min_score: float = 0.08,
    max_per_doc: int | None = 5,
    max_per_article: int | None = 1,
    max_queries: int = 10,
) -> list[NormChunk]:
    """Готовит релевантные фрагменты нормативки для юридического агента.

    Без embedder строится быстрый лексический индекс. Чтобы не пересобирать его
    на каждый запрос, передайте заранее созданный build_word_overlap_index(chunks).
    max_per_article не даёт длинной статье занять всю выдачу несколькими чанками.

    Результат детерминирован для одного текста и корпуса, поэтому повторные
    уточняющие вопросы в диалоге не запускают поиск заново: срабатывает
    ограниченный LRU-кэш RAG-выдачи.
    """
    cache_key = _context_cache_key(
        contract_text,
        chunks,
        embedder,
        top_k,
        min_score,
        max_per_doc,
        max_per_article,
        max_queries,
    )
    if cache_key is not None:
        with _RAG_CONTEXT_LOCK:
            cached = _RAG_CONTEXT_CACHE.get(cache_key)
            if cached is not None:
                _RAG_CONTEXT_CACHE.move_to_end(cache_key)
                return list(cached)

    if embedder is None or isinstance(embedder, WordOverlapEmbedder):
        embedder = WordOverlapIndex(chunks)
    queries, weights = _build_weighted_queries(
        contract_text, max_queries=max_queries
    )
    found = search_norms_many(
        queries,
        chunks,
        embedder,
        top_k,
        min_score=min_score,
        max_per_doc=max_per_doc,
        max_per_article=max_per_article,
        weights=weights,
    )
    if cache_key is not None:
        with _RAG_CONTEXT_LOCK:
            _RAG_CONTEXT_CACHE[cache_key] = tuple(found)
            _RAG_CONTEXT_CACHE.move_to_end(cache_key)
            while len(_RAG_CONTEXT_CACHE) > _RAG_CONTEXT_CACHE_MAX:
                _RAG_CONTEXT_CACHE.popitem(last=False)
    return found


_RAG_CONTEXT_CACHE_MAX = 32
_RAG_CONTEXT_CACHE: OrderedDict[tuple, tuple[NormChunk, ...]] = OrderedDict()
_RAG_CONTEXT_LOCK = threading.Lock()


def _context_cache_key(
    contract_text: str,
    chunks: list[NormChunk],
    embedder: Embedder | WordOverlapIndex | None,
    top_k: int,
    min_score: float,
    max_per_doc: int | None,
    max_per_article: int | None,
    max_queries: int,
) -> tuple | None:
    """Ключ кэша только для штатного лексического поиска по этому корпусу."""
    if embedder is not None and not isinstance(
        embedder, (WordOverlapEmbedder, WordOverlapIndex)
    ):
        return None
    if isinstance(embedder, WordOverlapIndex) and (
        embedder.chunks is not chunks and embedder.chunks != chunks
    ):
        return None
    corpus_hasher = hashlib.sha256()
    for chunk in chunks:
        corpus_hasher.update(chunk.doc_id.encode("utf-8"))
        corpus_hasher.update(b"\x00")
        corpus_hasher.update(chunk.section.encode("utf-8"))
        corpus_hasher.update(b"\x00")
        corpus_hasher.update(str(chunk.page).encode("utf-8"))
        corpus_hasher.update(b"\x00")
        corpus_hasher.update(chunk.text.encode("utf-8"))
        corpus_hasher.update(b"\x1f")
    corpus_hash = corpus_hasher.hexdigest()
    query_hash = hashlib.sha256(
        (contract_text or "").encode("utf-8")
    ).hexdigest()
    return (
        query_hash,
        corpus_hash,
        top_k,
        min_score,
        max_per_doc,
        max_per_article,
        max_queries,
    )


def clear_context_cache() -> None:
    """Очищает кэш RAG-выдачи (например, между тестами)."""
    with _RAG_CONTEXT_LOCK:
        _RAG_CONTEXT_CACHE.clear()
