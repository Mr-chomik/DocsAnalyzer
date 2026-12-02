import pytest

from app.rag import (
    NormChunk,
    build_word_overlap_embedder,
    cosine_similarity,
    load_norm_documents,
    search_norms,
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
