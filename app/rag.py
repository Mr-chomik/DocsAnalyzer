"""RAG по корпусу нормативных документов: загрузка, чанкинг и поиск."""

from __future__ import annotations

import math
import re
from collections import Counter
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
        text = path.read_text(encoding="utf-8")
        doc_title = _extract_title(text) or path.stem
        for i, section in enumerate(_split_sections(text)):
            for j, part in enumerate(_split_long_section(section)):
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


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def build_vocabulary(texts: list[str]) -> list[str]:
    vocab: set[str] = set()
    for t in texts:
        vocab.update(_tokenize(t))
    return sorted(vocab)


class WordOverlapEmbedder:
    """Лексический эмбеддер без внешних зависимостей."""

    def __init__(self, vocabulary: list[str]):
        self._vocab = vocabulary

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(_tokenize(t).count(w)) for w in self._vocab] for t in texts]


def build_word_overlap_embedder(chunks: list[NormChunk]) -> WordOverlapEmbedder:
    vocab = build_vocabulary([c.text for c in chunks])
    return WordOverlapEmbedder(vocab)


class WordOverlapIndex:
    """Разреженный лексический индекс: TF-косинус по обратному индексу.

    В отличие от WordOverlapEmbedder не строит плотные векторы размером со весь
    словарь, поэтому поиск по корпусу на сотни тысяч слов занимает миллисекунды.
    """

    def __init__(self, chunks: list[NormChunk]):
        self.chunks = list(chunks)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._norms: list[float] = []
        for index, chunk in enumerate(self.chunks):
            counts = Counter(_tokenize(chunk.text))
            self._norms.append(math.sqrt(sum(tf * tf for tf in counts.values())))
            for token, tf in counts.items():
                self._postings.setdefault(token, []).append((index, tf))

    def _scores(self, query: str) -> dict[int, float]:
        query_counts = Counter(_tokenize(query))
        query_norm = math.sqrt(sum(tf * tf for tf in query_counts.values()))
        if query_norm == 0.0:
            return {}
        dot: dict[int, float] = {}
        for token, query_tf in query_counts.items():
            for index, chunk_tf in self._postings.get(token, ()):
                dot[index] = dot.get(index, 0.0) + query_tf * chunk_tf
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
    ) -> list[tuple[NormChunk, float]]:
        _validate_search_args(top_k, min_score, max_per_doc)
        scored = [
            (self.chunks[index], score)
            for index, score in self._scores(query).items()
        ]
        return _rank_scored(scored, top_k, min_score, max_per_doc)

    def search_many_scored(
        self,
        queries: list[str],
        top_k: int = 8,
        *,
        min_score: float = 0.0,
        max_per_doc: int | None = None,
    ) -> list[tuple[NormChunk, float]]:
        _validate_search_args(top_k, min_score, max_per_doc)
        best: dict[str, tuple[NormChunk, float]] = {}
        for query in queries:
            if not isinstance(query, str) or not query.strip():
                continue
            for index, score in self._scores(query.strip()).items():
                chunk = self.chunks[index]
                previous = best.get(chunk.doc_id)
                if previous is None or score > previous[1]:
                    best[chunk.doc_id] = (chunk, score)
        return _rank_scored(list(best.values()), top_k, min_score, max_per_doc)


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
    top_k: int, min_score: float, max_per_doc: int | None
) -> None:
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k должен быть положительным целым")
    if not isinstance(min_score, (int, float)) or not math.isfinite(min_score):
        raise ValueError("min_score должен быть конечным числом")
    if max_per_doc is not None and (
        type(max_per_doc) is not int or max_per_doc <= 0
    ):
        raise ValueError("max_per_doc должен быть положительным целым или None")


def _rank_scored(
    scored: list[tuple[NormChunk, float]],
    top_k: int,
    min_score: float,
    max_per_doc: int | None,
) -> list[tuple[NormChunk, float]]:
    scored.sort(key=lambda pair: pair[1], reverse=True)
    result: list[tuple[NormChunk, float]] = []
    per_doc: dict[str, int] = {}
    for chunk, score in scored:
        if score <= 0 or score < min_score:
            continue
        if max_per_doc is not None and per_doc.get(chunk.doc_title, 0) >= max_per_doc:
            continue
        result.append((chunk, score))
        per_doc[chunk.doc_title] = per_doc.get(chunk.doc_title, 0) + 1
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
) -> list[tuple[NormChunk, float]]:
    """Возвращает top_k фрагментов с оценкой релевантности.

    min_score отсекает слабые совпадения (для честного ответа «данных нет»),
    max_per_doc не даёт одному документу занять всю выдачу.
    """
    _validate_search_args(top_k, min_score, max_per_doc)
    if not chunks:
        return []
    if isinstance(embedder, WordOverlapIndex):
        _check_index_corpus(embedder, chunks)
        return embedder.search_scored(
            query, top_k, min_score=min_score, max_per_doc=max_per_doc
        )
    chunk_vectors = embedder.embed([c.text for c in chunks])
    if len(chunk_vectors) != len(chunks):
        raise ValueError("Число векторов отличается от числа фрагментов")
    query_vector = _query_vector(embedder, query)
    scored = [
        (chunk, cosine_similarity(query_vector, vec))
        for chunk, vec in zip(chunks, chunk_vectors)
    ]
    return _rank_scored(scored, top_k, min_score, max_per_doc)


def search_norms(
    query: str,
    chunks: list[NormChunk],
    embedder: Embedder | WordOverlapIndex,
    top_k: int = 3,
    *,
    min_score: float = 0.0,
    max_per_doc: int | None = None,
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
    with_scores: bool = False,
):
    """Ищет по нескольким запросам сразу и объединяет результаты без дублей.

    Для WordOverlapIndex используется обратный индекс: считаются только
    фрагменты, где встречаются слова запроса. Для внешних эмбеддеров векторы
    корпуса считаются один раз. В обоих случаях остаётся лучшая оценка.
    """
    _validate_search_args(top_k, min_score, max_per_doc)
    if not chunks or not queries:
        return []
    if isinstance(embedder, WordOverlapIndex):
        _check_index_corpus(embedder, chunks)
        result = embedder.search_many_scored(
            queries, top_k, min_score=min_score, max_per_doc=max_per_doc
        )
        return result if with_scores else [chunk for chunk, _ in result]
    chunk_vectors = embedder.embed([c.text for c in chunks])
    if len(chunk_vectors) != len(chunks):
        raise ValueError("Число векторов отличается от числа фрагментов")
    best: dict[str, tuple[NormChunk, float]] = {}
    for query in queries:
        if not isinstance(query, str) or not query.strip():
            continue
        query_vector = _query_vector(embedder, query.strip())
        for chunk, vec in zip(chunks, chunk_vectors):
            score = cosine_similarity(query_vector, vec)
            previous = best.get(chunk.doc_id)
            if previous is None or score > previous[1]:
                best[chunk.doc_id] = (chunk, score)
    result = _rank_scored(list(best.values()), top_k, min_score, max_per_doc)
    return result if with_scores else [chunk for chunk, _ in result]


# Темы, по которым имеет смысл искать нормативку в тексте договора.
# Запросы короткие: так лексический поиск не размывается служебными словами.
_TOPIC_QUERIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("неустойка штраф пени", ("неустойк", "штраф", "пен", "просрочк")),
    ("ответственность убытки возмещение", ("ответственност", "убыт", "возмещен")),
    ("оплата аванс предоплата расчет", ("оплат", "предоплат", "аванс", "расчет")),
    ("расторжение отказ от договора", ("расторж", "односторонн", "отказ от договора")),
    ("сроки исполнения просрочка", ("срок", "просроч", "дата")),
    ("подсудность споры претензия", ("подсуд", "арбитраж", "спор", "претенз")),
    ("персональные данные конфиденциальность", ("персональн", "конфиденц")),
    ("налоги ндс счет-фактура", ("ндс", "налог", "счет-фактур")),
    ("закупки контракт тендер", ("закупк", "контракт", "тендер")),
    ("банкротство ликвидация", ("банкрот", "ликвидац", "несостоятельн")),
    ("крупная сделка заинтересованность", ("крупн", "заинтересованн")),
    ("гарантийные обязательства качество", ("гарант", "качеств", "недостатк")),
    ("договор условия обязательства", ("договор", "соглашен", "контракт")),
)


def build_queries(contract_text: str, max_queries: int = 8) -> list[str]:
    """Строит набор поисковых запросов по темам, найденным в договоре."""
    if type(max_queries) is not int or max_queries <= 0:
        raise ValueError("max_queries должен быть положительным целым")
    text = (contract_text or "").lower().replace("ё", "е")
    queries: list[str] = []
    for query, markers in _TOPIC_QUERIES:
        if any(marker in text for marker in markers):
            queries.append(query)
            if len(queries) >= max_queries:
                break
    return queries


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
    top_k: int = 8,
    min_score: float = 0.08,
    max_per_doc: int | None = 3,
    max_queries: int = 8,
) -> list[NormChunk]:
    """Готовит релевантные фрагменты нормативки для юридического агента.

    Без embedder строится быстрый лексический индекс. Чтобы не пересобирать его
    на каждый запрос, передайте заранее созданный build_word_overlap_index(chunks).
    """
    if embedder is None or isinstance(embedder, WordOverlapEmbedder):
        embedder = WordOverlapIndex(chunks)
    queries = build_queries(contract_text, max_queries=max_queries)
    return search_norms_many(
        queries,
        chunks,
        embedder,
        top_k,
        min_score=min_score,
        max_per_doc=max_per_doc,
    )
