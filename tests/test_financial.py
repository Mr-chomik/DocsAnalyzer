import json
from types import SimpleNamespace

from app.agents import financial
from app.config import STRONG_MODEL
from app.parser import as_client

CONTRACT = (
    "ДОГОВОР ПОСТАВКИ\n"
    "2. Цена и порядок расчётов\n"
    "Оплата производится авансовым платежом в размере 100% стоимости товара.\n"
    "7. Реквизиты сторон\n"
    "Поставщик: ООО «Ромашка», ИНН 7700000001. "
    "Покупатель: ООО «Туманный лес», ИНН 7700000002."
)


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


def _lookup(payloads):
    calls = []

    def lookup(inn):
        calls.append(inn)
        return payloads[inn]

    return lookup, calls


def _card(**overrides):
    payload = {
        "found": True,
        "inn": "7700000001",
        "name": "ООО «Ромашка»",
        "status": "active",
        "bankruptcy": False,
        "sanctions": [],
        "risk_level": "low",
        "registered": "2015-04-01",
        "source": "локальный каталог-имитация",
    }
    payload.update(overrides)
    return payload


def test_extract_counterparties_and_roles():
    parties = financial.extract_counterparties(CONTRACT)
    assert parties == [
        {"inn": "7700000001", "roles": ["Поставщик"]},
        {"inn": "7700000002", "roles": ["Покупатель"]},
    ]


def test_financial_without_client_reports_counterparty():
    lookup, calls = _lookup({"7700000001": _card(), "7700000002": _card()})
    report = financial.analyze(CONTRACT, counterparty_lookup=lookup)
    assert calls == ["7700000001", "7700000002"]
    assert "## Проверка контрагента" in report
    assert "ООО «Ромашка»" in report
    assert "низкий риск" in report
    assert "LLM-клиент не настроен" in report


def test_financial_with_client_passes_counterparty_and_requirements():
    lookup, _ = _lookup({"7700000001": _card()})
    client, completions = _client(
        "## Финансовые риски\n\n"
        "Риск: предоплата 100% превышает лимит 30%. Пункт 2."
    )
    report = financial.analyze(
        CONTRACT,
        ["предоплата не выше 30%"],
        client=client,
        counterparty_lookup=lookup,
    )
    assert "Риск: предоплата 100%" in report
    assert "## Проверка контрагента" in report
    assert "«предоплата не выше 30%» — отражено в отчёте." in report

    call = completions.calls[0]
    assert call["model"] == STRONG_MODEL
    prompt = call["messages"][1]["content"]
    assert "предоплата не выше 30%" in prompt
    assert "ООО «Ромашка»" in prompt
    assert "КОНТРАГЕНТЫ" in prompt
    assert "ТЕКСТ ДОГОВОРА" in prompt


def test_financial_rejects_suspicious_tool_output():
    lookup, _ = _lookup({"7700000001": _card()})
    verdicts = []

    def screener(tool, payload):
        return {
            "source": "tool_output",
            "tool": tool,
            "verdict": "suspicious",
            "reason": "инъекция в ответе MCP",
        }

    report = financial.analyze(
        CONTRACT,
        counterparty_lookup=lookup,
        tool_screener=screener,
        on_tool_verdict=verdicts.append,
    )
    assert "отклонён safety-агентом" in report
    assert "ООО «Ромашка»" not in report
    assert verdicts[0]["verdict"] == "suspicious"


def test_financial_survives_lookup_error():
    def lookup(inn):
        raise RuntimeError("MCP недоступен")

    report = financial.analyze(CONTRACT, counterparty_lookup=lookup)
    assert "проверка не выполнена" in report
    assert "MCP недоступен" in report


def test_financial_reports_missing_inn():
    report = financial.analyze("Договор без реквизитов.")
    assert "ИНН в договоре не найден" in report


def test_financial_empty_contract():
    report = financial.analyze("", counterparty_lookup=lambda inn: {})
    assert "Договор не передан" in report


def test_financial_marks_high_risk_counterparty():
    lookup, _ = _lookup(
        {"7700000002": _card(inn="7700000002", bankruptcy=True, risk_level="high")}
    )
    report = financial.analyze(
        "Покупатель: ООО «Туманный лес», ИНН 7700000002.",
        counterparty_lookup=lookup,
    )
    assert "банкротство: да" in report
    assert "высокий риск" in report


def test_financial_tool_output_is_json_serializable_for_screener():
    lookup, _ = _lookup({"7700000001": _card()})
    seen = []

    def screener(tool, payload):
        seen.append(json.loads(json.dumps(payload, ensure_ascii=False)))
        return {"verdict": "safe", "source": "tool_output", "tool": tool}

    financial.analyze(
        "Поставщик: ООО «Ромашка», ИНН 7700000001.",
        counterparty_lookup=lookup,
        tool_screener=screener,
    )
    assert seen[0]["name"] == "ООО «Ромашка»"


def test_financial_stops_when_tool_step_limit_exhausted():
    from app.budget import SessionBudget

    lookup, calls = _lookup(
        {"7700000001": _card(), "7700000002": _card(inn="7700000002")}
    )
    budget = SessionBudget(max_steps=1, max_tokens=10_000, max_cost_rub=None)
    report = financial.analyze(
        CONTRACT, counterparty_lookup=lookup, budget=budget
    )
    assert calls == ["7700000001"]
    assert "лимит шагов инструментов" in report
    assert "ООО «Ромашка»" in report
    assert budget.steps_exhausted is True
