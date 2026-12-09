import pytest

import app.rag as rag_module
from app.rag import (
    MAX_CHUNK_CHARS,
    NormChunk,
    YandexEmbedder,
    build_norm_context,
    build_queries,
    build_word_overlap_embedder,
    build_word_overlap_index,
    clear_context_cache,
    cosine_similarity,
    format_citation,
    load_norm_documents,
    missing_contract_types,
    search_norms,
    search_norms_many,
    search_norms_scored,
)


def _write_corpus(tmp_path):
    (tmp_path / "gk.md").write_text(
        "# Гражданский кодекс РФ\n\n"
        "## Статья 421. Свобода договора\n\n"
        "Стороны свободны в заключении договора.\n\n"
        "## Статья 395. Ответственность за пользование чужими средствами\n\n"
        "За пользование чужими денежными средствами начисляются проценты.\n",
        encoding="utf-8",
    )
    (tmp_path / "fz.md").write_text(
        "# Закон о закупках\n\n"
        "## Статья 34. Ответственность\n\n"
        "За нарушение условий контракта начисляются штрафы и пени.\n"
        "<!-- page: 7 -->\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "# Служебный файл\n\n## Раздел\n\nНе должен попасть в индекс.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_load_norm_documents_splits_by_sections(tmp_path):
    chunks = load_norm_documents(_write_corpus(tmp_path))
    assert len(chunks) == 3
    assert all(chunk.doc_title for chunk in chunks)
    assert any(chunk.section.startswith("Статья 421") for chunk in chunks)


def test_load_norm_documents_skips_readme(tmp_path):
    chunks = load_norm_documents(_write_corpus(tmp_path))
    assert all("Служебный файл" not in chunk.doc_title for chunk in chunks)


def test_load_norm_documents_reads_page_marker(tmp_path):
    chunks = load_norm_documents(_write_corpus(tmp_path))
    page_chunk = next(chunk for chunk in chunks if chunk.page is not None)
    assert page_chunk.page == 7
    assert page_chunk.doc_title == "Закон о закупках"


def test_search_norms_finds_relevant_section(tmp_path):
    chunks = load_norm_documents(_write_corpus(tmp_path))
    embedder = build_word_overlap_embedder(chunks)
    top = search_norms("штрафы за нарушение", chunks, embedder, top_k=1)
    assert len(top) == 1
    assert "Статья 34" in top[0].section


def test_search_norms_returns_empty_without_chunks():
    assert search_norms("любой запрос", [], build_word_overlap_embedder([])) == []


def test_search_norms_validation():
    with pytest.raises(ValueError):
        search_norms("q", [NormChunk("id", "doc", "sec", None, "text")], None, top_k=0)


def test_cosine_similarity_edges():
    assert cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([], [])


def _chunk(doc_id="doc#0", title="Документ", section="Статья 1", text="штраф"):
    return NormChunk(doc_id, title, section, None, text)


def test_load_norm_documents_skips_preamble(tmp_path):
    (tmp_path / "doc.md").write_text(
        "# Документ\n\n<!-- source: https://example.test -->\n\n"
        "Служебная преамбула.\n\n"
        "## Статья 1. Норма\n\nТекст нормы.\n",
        encoding="utf-8",
    )
    chunks = load_norm_documents(tmp_path)
    assert len(chunks) == 1
    assert chunks[0].doc_title == "Документ"
    assert "Служебная преамбула" not in chunks[0].text


def test_load_norm_documents_skips_sources_file(tmp_path):
    (tmp_path / "SOURCES.md").write_text(
        "# Источники\n\n## Таблица\n\nМетаданные корпуса.\n", encoding="utf-8"
    )
    (tmp_path / "doc.md").write_text(
        "# Документ\n\n## Статья 1. Норма\n\nТекст.\n", encoding="utf-8"
    )
    chunks = load_norm_documents(tmp_path)
    assert len(chunks) == 1
    assert chunks[0].doc_title == "Документ"


def test_load_norm_documents_splits_long_articles(tmp_path):
    paragraph = "Слово " * 400
    body = "\n\n".join(paragraph for _ in range(5))
    (tmp_path / "long.md").write_text(
        f"# Длинный документ\n\n## Статья 34. Большая статья\n\n{body}\n",
        encoding="utf-8",
    )
    chunks = load_norm_documents(tmp_path)
    assert len(chunks) > 1
    assert all(chunk.section == "Статья 34. Большая статья" for chunk in chunks)
    assert len({chunk.doc_id for chunk in chunks}) == len(chunks)
    assert all(len(chunk.text) <= MAX_CHUNK_CHARS + 200 for chunk in chunks)


def test_search_norms_min_score_filters_weak_matches():
    chunks = [_chunk(text="штраф"), _chunk("doc#1", text="яблоко")]
    embedder = build_word_overlap_embedder(chunks)
    found = search_norms_scored("штраф", chunks, embedder, min_score=0.5)
    assert len(found) == 1
    assert found[0][0].text == "штраф"
    assert search_norms_scored("банан", chunks, embedder, min_score=0.5) == []


def test_search_norms_max_per_doc():
    chunks = [
        _chunk("doc#0", title="Один", section="Статья 1", text="штраф"),
        _chunk("doc#1", title="Один", section="Статья 2", text="штраф"),
        _chunk("doc#2", title="Другой", section="Статья 3", text="штраф"),
    ]
    embedder = build_word_overlap_embedder(chunks)
    found = search_norms("штраф", chunks, embedder, top_k=3, max_per_doc=1)
    assert len(found) == 2
    assert {chunk.doc_title for chunk in found} == {"Один", "Другой"}


def test_search_norms_many_merges_without_duplicates():
    chunks = [
        _chunk("a#0", title="А", section="Ст. 1", text="штраф неустойка"),
        _chunk("b#0", title="Б", section="Ст. 2", text="оплата аванс"),
        _chunk("c#0", title="В", section="Ст. 3", text="персональные данные"),
    ]
    embedder = build_word_overlap_embedder(chunks)
    found = search_norms_many(
        ["штраф", "оплата", "штраф"], chunks, embedder, top_k=3
    )
    assert len(found) == 2
    assert len({chunk.doc_id for chunk in found}) == 2
    scored = search_norms_many(
        ["штраф"], chunks, embedder, top_k=1, with_scores=True
    )
    assert isinstance(scored[0], tuple)
    assert 0 < scored[0][1] <= 1


def test_build_queries_detects_contract_topics():
    queries = build_queries(
        "Неустойка за просрочку оплаты. Персональные данные передаются. НДС включён."
    )
    assert "неустойка штраф пени" in queries
    assert "оплата аванс предоплата расчет" in queries
    assert "персональные данные конфиденциальность" in queries
    assert "налоги ндс счет-фактура" in queries
    assert build_queries("") == []
    assert build_queries("Настоящий договор вступает в силу.") == [
        "договор условия обязательства"
    ]


def test_format_citation_with_and_without_page():
    with_page = _chunk("doc#0", "ГК РФ", "Статья 395", "текст")
    with_page = NormChunk(
        with_page.doc_id, with_page.doc_title, with_page.section, 42, with_page.text
    )
    assert format_citation(with_page) == "Источник: ГК РФ, Статья 395, стр. 42"
    assert format_citation(_chunk()) == "Источник: Документ, Статья 1"


def test_build_norm_context_finds_sources_and_returns_empty_without_match():
    chunks = [
        _chunk("a#0", "ГК РФ", "Статья 330", "неустойка штраф пени за просрочку"),
        _chunk("b#0", "ГК РФ", "Статья 395", "проценты за пользование средствами"),
    ]
    embedder = build_word_overlap_embedder(chunks)
    found = build_norm_context(
        "Договор предусматривает штраф за просрочку оплаты.", chunks, embedder
    )
    assert found
    assert any("штраф" in chunk.text for chunk in found)
    assert build_norm_context("Сегодня солнечная погода.", chunks, embedder) == []


def test_word_overlap_index_matches_dense_embedder():
    chunks = [
        _chunk("a#0", "А", "Ст. 1", "штраф неустойка просрочка"),
        _chunk("b#0", "Б", "Ст. 2", "оплата аванс предоплата"),
        _chunk("c#0", "В", "Ст. 3", "персональные данные конфиденциальность"),
    ]
    embedder = build_word_overlap_embedder(chunks)
    index = build_word_overlap_index(chunks)
    for query in ("штраф", "оплата", "персональные данные", "банан"):
        dense = search_norms_scored(query, chunks, embedder, top_k=3)
        sparse = search_norms_scored(query, chunks, index, top_k=3)
        assert [c.doc_id for c, _ in dense] == [c.doc_id for c, _ in sparse]
        assert [round(s, 6) for _, s in dense] == [round(s, 6) for _, s in sparse]


def test_word_overlap_index_empty_corpus():
    index = build_word_overlap_index([])
    assert search_norms("штраф", [], index) == []


def test_word_overlap_index_rejects_foreign_corpus():
    index = build_word_overlap_index([_chunk()])
    other = [_chunk("other#0", text="другое")]
    with pytest.raises(ValueError):
        search_norms("штраф", other, index)


def test_build_norm_context_builds_index_by_default():
    chunks = [
        _chunk("a#0", "ГК РФ", "Статья 330", "неустойка штраф пени за просрочку"),
        _chunk("b#0", "ГК РФ", "Статья 395", "проценты за пользование средствами"),
    ]
    found = build_norm_context("Штраф за просрочку оплаты.", chunks)
    assert found
    assert all(chunk.doc_title == "ГК РФ" for chunk in found)
    assert build_norm_context("Сегодня солнечная погода.", chunks) == []


def test_build_norm_context_caches_repeated_retrieval(monkeypatch):
    clear_context_cache()
    chunks = [
        _chunk("a#0", "ГК РФ", "Статья 330", "неустойка штраф пени за просрочку"),
        _chunk("b#0", "ГК РФ", "Статья 395", "проценты за пользование средствами"),
    ]
    index = build_word_overlap_index(chunks)
    calls = []
    original = rag_module.search_norms_many

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(rag_module, "search_norms_many", counting)
    contract = "Договор предусматривает штраф за просрочку оплаты."

    first = build_norm_context(contract, chunks, index)
    second = build_norm_context(contract, chunks, index)

    assert len(calls) == 1
    assert [chunk.doc_id for chunk in first] == [
        chunk.doc_id for chunk in second
    ]


def test_load_norm_documents_strips_navigation_lines(tmp_path):
    (tmp_path / "doc.md").write_text(
        "# Документ\n\n"
        "## Статья 330. Понятие неустойки\n\n"
        "Неустойкой признается денежная сумма.\n\n"
        "< Статья 329. Способы обеспечения обязательств\n\n"
        ">Статья 331. Форма соглашения о неустойке\n\n"
        "N 51-ФЗ\n\n"
        "## Статья 331. Форма соглашения\n\n"
        "Соглашение совершается письменно.\n",
        encoding="utf-8",
    )
    chunks = load_norm_documents(tmp_path)
    assert len(chunks) == 2
    joined = "\n".join(chunk.text for chunk in chunks)
    assert "< Статья" not in joined
    assert ">Статья" not in joined
    assert "N 51-ФЗ" not in joined


def test_load_norm_documents_skips_navigation_only_sections(tmp_path):
    (tmp_path / "doc.md").write_text(
        "# Документ\n\n"
        "## Статья 1. Пустая\n\n"
        "< Статья 0. Соседняя\n\n"
        ">Статья 2. Соседняя\n\n"
        "N 51-ФЗ\n\n"
        "## Статья 2. Содержательная\n\n"
        "Здесь есть текст нормы.\n\n"
        "## Статья 3. Утратила силу\n\n"
        "с 1 июля 2018 года. - Федеральный закон от 31.12.2017 N 504-ФЗ.\n",
        encoding="utf-8",
    )
    chunks = load_norm_documents(tmp_path)
    assert len(chunks) == 1
    assert chunks[0].section.startswith("Статья 2")


def test_search_norms_matches_word_forms():
    chunks = [
        _chunk(
            "a#0",
            "ГК РФ",
            "Статья 330",
            "Неустойкой (штрафом, пеней) признается денежная сумма.",
        ),
        _chunk(
            "b#0",
            "ГК РФ",
            "Статья 431",
            "Поставщик обязан предоставить документы.",
        ),
    ]
    embedder = build_word_overlap_embedder(chunks)
    for query in ("неустойка", "неустойкой", "штраф", "штрафом", "пени"):
        found = search_norms(query, chunks, embedder, top_k=1)
        assert found and found[0].doc_id == "a#0", query
    assert search_norms("предоплата", chunks, embedder, top_k=1) == []


def test_search_norms_max_per_article():
    chunks = [
        _chunk("a#0", "ГК РФ", "Статья 34", "штраф"),
        _chunk("a#0-1", "ГК РФ", "Статья 34", "штраф"),
        _chunk("a#1", "ГК РФ", "Статья 35", "штраф"),
    ]
    embedder = build_word_overlap_embedder(chunks)
    found = search_norms(
        "штраф", chunks, embedder, top_k=3, max_per_article=1
    )
    assert len(found) == 2
    assert {chunk.section for chunk in found} == {"Статья 34", "Статья 35"}


def test_build_queries_detects_contract_types():
    cases = {
        "Договор поставки товаров.": "поставка товар",
        "Договор подряда на выполнение работ.": "подряд работы",
        "Договор возмездного оказания услуг.": "услуги оказание",
        "Договор аренды помещения.": "аренда имущество",
        "Договор купли-продажи товара.": "купля-продажа товар",
    }
    for text, expected in cases.items():
        assert expected in build_queries(text), text


def test_missing_contract_types_reports_uncovered_types():
    chunks = [
        _chunk(
            "gk-rf-2-postavka#0",
            "Поставка",
            "Статья 508",
            "поставка товаров",
        )
    ]
    assert missing_contract_types("Договор поставки товаров.", chunks) == []
    assert missing_contract_types("Договор аренды квартиры.", chunks) == [
        "аренда"
    ]
    assert missing_contract_types("Договор купли-продажи товара.", chunks) == [
        "купля-продажа"
    ]
    assert missing_contract_types("Сегодня солнечная погода.", chunks) == []


def test_yandex_embedder_uses_doc_and_query_models():
    from types import SimpleNamespace

    class FakeEmbeddings:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 2.0])])

    embeddings = FakeEmbeddings()
    client = SimpleNamespace(embeddings=embeddings)
    embedder = YandexEmbedder(
        client, doc_model="doc-model", query_model="query-model"
    )

    assert embedder.embed(["первый", "второй"]) == [[1.0, 2.0], [1.0, 2.0]]
    assert embedder.embed_query("запрос") == [1.0, 2.0]
    assert [call["model"] for call in embeddings.calls] == [
        "doc-model",
        "doc-model",
        "query-model",
    ]
    assert all("dimensions" in call for call in embeddings.calls)
