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


def test_extract_counterparties_roles_in_different_contract_formats():
    cases = {
        "inline": (
            "Поставщик: ООО «А», ИНН 7700000001 и "
            "Покупатель: ООО «Б», ИНН 7700000002"
        ),
        "reverse": (
            "Покупатель: ООО «Б», ИНН 7700000002. "
            "Поставщик: ООО «А», ИНН 7700000001."
        ),
        "preamble": (
            "ООО «А», именуемое в дальнейшем «Поставщик», ИНН 7700000001, и "
            "ООО «Б», именуемое в дальнейшем «Покупатель», ИНН 7700000002, "
            "заключили договор."
        ),
        "preamble_rev": (
            "ООО «Б», именуемое в дальнейшем «Покупатель», ИНН 7700000002, и "
            "ООО «А», именуемое в дальнейшем «Поставщик», ИНН 7700000001, "
            "заключили договор."
        ),
        "dash_alias": (
            "ООО «А» (далее — Поставщик), ИНН 7700000001; "
            "ООО «Б» (далее — Покупатель), ИНН 7700000002."
        ),
        "parenthesis": (
            "ООО «А», ИНН 7700000001 (Поставщик); "
            "ООО «Б», ИНН 7700000002 (Покупатель)."
        ),
        "reqs": (
            "7. Реквизиты сторон\n"
            "Поставщик: ООО «А», ИНН 7700000001\n"
            "Покупатель: ООО «Б», ИНН 7700000002"
        ),
        "repeat_inn": (
            "Поставщик: ООО «А», ИНН 7700000001. "
            "Покупатель: ООО «Б», ИНН 7700000002. "
            "Поставщик: ООО «А», ИНН 7700000001."
        ),
        "adjacent": (
            "Поставщик ООО «А» ИНН 7700000001 "
            "Покупатель ООО «Б» ИНН 7700000002"
        ),
        "declined": (
            "Между Поставщиком ООО «А» (ИНН 7700000001) и "
            "Покупателем ООО «Б» (ИНН 7700000002)"
        ),
        "alias_after_only": (
            "ООО «А», ИНН 7700000001, именуемое в дальнейшем «Поставщик»."
        ),
        "no_role": (
            "ООО «А», ИНН 7700000001; ООО «Б», ИНН 7700000002."
        ),
        "foreign_word_is_not_role": (
            "Непоставщик: ООО «А», ИНН 7700000001; "
            "Покупатель: ООО «Б», ИНН 7700000002."
        ),
    }
    expected_first = {
        "no_role": "Контрагент",
        "foreign_word_is_not_role": "Контрагент",
    }
    expected_second = {"no_role": "Контрагент"}
    for name, text in cases.items():
        parties = financial.extract_counterparties(text)
        by_inn = {party["inn"]: party["roles"] for party in parties}
        if name == "alias_after_only":
            assert by_inn == {"7700000001": ["Поставщик"]}, name
            continue
        assert by_inn["7700000001"] == [
            expected_first.get(name, "Поставщик")
        ], name
        assert by_inn["7700000002"] == [
            expected_second.get(name, "Покупатель")
        ], name


def test_extract_counterparties_declined_roles():
    cases = {
        "Между Продавцом ООО «А» (ИНН 7700000001) и "
        "Исполнителем ООО «Б» (ИНН 7700000002)": ["Продавец", "Исполнитель"],
        "Арендодателем ООО «А», ИНН 7700000001, и "
        "Арендатором ООО «Б», ИНН 7700000002": [
            "Арендодатель",
            "Арендатор",
        ],
    }
    for text, roles in cases.items():
        parties = financial.extract_counterparties(text)
        assert [party["roles"] for party in parties] == [
            [role] for role in roles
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
    assert "«не проверено»" in call["messages"][0]["content"]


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
