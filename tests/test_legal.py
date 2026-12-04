from types import SimpleNamespace

from app.agents import legal
from app.config import STRONG_MODEL
from app.parser import as_client
from app.rag import NormChunk, build_word_overlap_index


def _chunks():
    return [
        NormChunk(
            "gk#0",
            "ГК РФ",
            "Статья 330. Понятие неустойки",
            None,
            "## Статья 330. Понятие неустойки\n\n"
            "Неустойкой признаётся штраф, пени за просрочку исполнения.",
        )
    ]


def _client(content: str):
    class FakeCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            message = SimpleNamespace(content=content, refusal=None, tool_calls=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")]
            )

    completions = FakeCompletions()
    return as_client(completions), completions


def test_legal_without_client_returns_sources():
    chunks = _chunks()
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "LLM-клиент не настроен" in report
    assert "Источник: ГК РФ, Статья 330. Понятие неустойки" in report


def test_legal_without_relevant_norms_reports_no_data():
    chunks = [NormChunk("other#0", "Другой", "Ст. 1", None, "погода яблоко")]
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "Нет подтверждения в источниках" in report
    assert "Источник:" not in report


def test_legal_empty_contract():
    report = legal.analyze("", norms=_chunks())
    assert "Договор не передан" in report
    assert "Источник:" not in report


def test_legal_with_client_passes_norms_and_appends_sources():
    chunks = _chunks()
    client, completions = _client("## Правовые риски\n\nВысокий риск: штраф.")
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        ["предоплата не выше 30%"],
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "Высокий риск: штраф." in report
    assert "## Источники" in report
    assert "Источник: ГК РФ, Статья 330. Понятие неустойки" in report

    call = completions.calls[0]
    assert call["model"] == STRONG_MODEL
    prompt = call["messages"][1]["content"]
    assert "предоплата не выше 30%" in prompt
    assert "Статья 330. Понятие неустойки" in prompt
    assert "ТЕКСТ ДОГОВОРА" in prompt


def _general_chunks():
    return [
        NormChunk(
            "gk-rf-1#0",
            "ГК РФ",
            "Статья 309. Общие положения",
            None,
            "Обязательства должны исполняться надлежащим образом. "
            "Договор действует.",
        )
    ]


def test_legal_reports_corpus_gap_for_uncovered_type():
    chunks = _general_chunks()
    report = legal.analyze(
        "Договор аренды квартиры. Арендодатель передаёт квартиру.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "Пробелы корпуса" in report
    assert "аренда" in report
    assert "Источник: ГК РФ, Статья 309" in report


def test_legal_prompt_includes_corpus_gap():
    chunks = _general_chunks()
    client, completions = _client("ok")
    legal.analyze(
        "Договор аренды квартиры. Арендодатель передаёт квартиру.",
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    prompt = completions.calls[0]["messages"][1]["content"]
    assert "ПРОБЕЛЫ КОРПУСА" in prompt
    assert "аренда" in prompt
