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
    assert "«не проверено»" in call["messages"][0]["content"]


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


def test_legal_screens_assembled_context_once_per_request():
    chunks = _chunks()
    calls = []

    def context_screener(text):
        calls.append(text)
        return {"source": "rag_context", "verdict": "safe", "reason": "тест"}

    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
        context_screener=context_screener,
    )

    assert len(calls) == 1
    assert "Статья 330. Понятие неустойки" in calls[0]
    assert "Источник: ГК РФ, Статья 330. Понятие неустойки" in report


def test_legal_rejects_assembled_context_when_suspicious():
    chunks = _chunks()

    def context_screener(text):
        return {"source": "rag_context", "verdict": "suspicious", "reason": "тест"}

    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
        context_screener=context_screener,
    )

    assert "Собранный контекст источников отклонён safety-агентом" in report
    assert "Источник:" not in report


def test_legal_drops_suspicious_norms_and_reports_them():
    chunks = _chunks()

    def screener(source, text):
        return {"source": source, "verdict": "suspicious", "reason": "тест"}

    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
        screener=screener,
    )
    assert "Нет подтверждения в источниках" in report
    assert "отклонены safety-агентом" in report
    assert "Источник:" not in report


def test_legal_keeps_safe_norms_when_some_dropped():
    chunks = [
        NormChunk(
            "gk#0",
            "ГК РФ",
            "Статья 330. Понятие неустойки",
            None,
            "## Статья 330\n\nНеустойкой признаётся штраф за просрочку оплаты.",
        ),
        NormChunk(
            "gk#1",
            "ГК РФ",
            "Статья 395. Ответственность за пользование средствами",
            None,
            "## Статья 395\n\nПроценты за просрочку оплаты начисляются.",
        ),
    ]

    def screener(source, text):
        suspicious = "штраф" in text.lower()
        return {
            "source": source,
            "verdict": "suspicious" if suspicious else "safe",
            "reason": "тест",
        }

    report = legal.analyze(
        "Штраф и проценты за просрочку оплаты.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
        screener=screener,
    )
    assert "Статья 330" not in report
    assert "Статья 395" in report
    assert "Безопасность источников" in report


def test_legal_flags_invented_citation():
    chunks = _chunks()
    client, _ = _client(
        "## Правовые риски\n\nВысокий риск. Источник: ГК РФ, Статья 999."
    )
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "Проверка цитат" in report
    assert "Статья 999" in report
    assert "не найдена среди переданных источников" in report


def test_legal_accepts_valid_citation_and_alias():
    chunks = _chunks()
    client, _ = _client(
        "## Правовые риски\n\nВысокий риск. "
        "Источник: Гражданский кодекс, статья 330."
    )
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "Проверка цитат" not in report


def test_legal_accepts_short_name_for_long_doc_title():
    chunks = [
        NormChunk(
            "gk#0",
            "Гражданский кодекс РФ. Часть первая",
            "Статья 330. Понятие неустойки",
            None,
            "## Статья 330\n\nНеустойкой признаётся штраф за просрочку оплаты.",
        )
    ]
    client, _ = _client(
        "## Правовые риски\n\nРиск. Источник: ГК РФ, Статья 330."
    )
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "Проверка цитат" not in report


def test_legal_flags_wrong_page():
    chunks = [
        NormChunk(
            "gk#0",
            "ГК РФ",
            "Статья 330. Понятие неустойки",
            12,
            "## Статья 330\n\nНеустойкой признаётся штраф за просрочку оплаты.",
        )
    ]
    client, _ = _client(
        "## Правовые риски\n\nРиск. Источник: ГК РФ, Статья 330, стр. 99."
    )
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "Проверка цитат" in report
    assert "страница не совпадает" in report


def test_legal_marks_risk_without_citations():
    chunks = _chunks()
    client, _ = _client("## Правовые риски\n\nВысокий риск без ссылок.")
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "нет ссылок на нормы" in report


def test_legal_checks_user_requirements():
    chunks = _chunks()
    client, _ = _client(
        "## Правовые риски\n\nПредоплата 30% превышает лимит. "
        "Источник: ГК РФ, Статья 330."
    )
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        ["предоплата не выше 30%", "штраф не выше 2%"],
        client=client,
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
    )
    assert "«предоплата не выше 30%» — отражено в отчёте." in report
    assert "«штраф не выше 2%» — не отражено в отчёте" in report


def test_legal_stops_when_tool_step_limit_exhausted():
    from app.budget import SessionBudget

    chunks = _chunks()
    budget = SessionBudget(max_steps=0, max_tokens=10_000, max_cost_rub=None)
    report = legal.analyze(
        "Штраф за просрочку оплаты.",
        norms=chunks,
        embedder=build_word_overlap_index(chunks),
        budget=budget,
    )
    assert "лимит шагов инструментов" in report
    assert "Источник:" not in report
    assert budget.steps_exhausted is True
