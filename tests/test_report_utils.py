import pytest

from app.agents.report_utils import (
    _requirement_verdict,
    _verdict_from_cues,
    requirements_compliance_markdown,
    requirement_keys,
    strip_requirement_sections,
)
from app.rag import build_vocabulary


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("условие не нарушает требование", "соблюдено"),
        ("условие не противоречит требованию", "соблюдено"),
        ("требование выполнено", "соблюдено"),
        ("условие не превышает 30%", "соблюдено"),
        ("условие соблюдено", "соблюдено"),
        ("условие соответствует требованию", "соблюдено"),
        ("условие превышает 30%", "нарушено"),
        ("условие нарушает требование", "нарушено"),
        ("условие противоречит требованию", "нарушено"),
        ("требование не выполнено", "нарушено"),
        ("условие не соответствует требованию", "нарушено"),
        ("условие не соблюдено", "нарушено"),
        ("данных нет", None),
    ],
)
def test_verdict_from_cues_understands_negations_and_positive_forms(
    text, expected
):
    assert _verdict_from_cues(text) == expected


def _verdict_for(requirement, report):
    cleaned = strip_requirement_sections(report)
    return _requirement_verdict(
        requirement, set(build_vocabulary([cleaned])), cleaned
    )


def test_requirement_verdicts_distinguish_compliance_violation_and_unknown():
    assert _verdict_for(
        "предоплата не выше 30%",
        "Предоплата 20% не превышает лимит 30%.",
    )[0] == "соблюдено"
    assert _verdict_for(
        "штраф не выше 2%",
        "Штраф 5% превышает лимит 2%.",
    )[0] == "нарушено"
    assert _verdict_for(
        "срок поставки не более 30 дней",
        "Сроки поставки в договоре не указаны.",
    )[0] == "не проверено"


def test_requirement_verdict_ignores_quoted_requirement_and_check_sections():
    requirement = "штраф не выше 2%"
    report = (
        "## Финансовые риски\n\n"
        "Штраф в договоре отсутствует, условие не согласовано.\n\n"
        "## Сверка с требованиями пользователя\n\n"
        "- «штраф не выше 2%» — не отражено в отчёте; требуется ручная проверка.\n\n"
        "## Учтённые требования пользователя\n\n"
        "- штраф не выше 2%\n"
    )
    verdict = _verdict_for(requirement, report)
    assert verdict[0] == "не проверено"
    assert "Сверка" not in verdict[1]
    assert "не отражено" not in verdict[1]

    quoted_only = (
        "## Финансовые риски\n\n"
        "В отчёте указано: «штраф не выше 2%» — не отражено."
    )
    assert _verdict_for(requirement, quoted_only)[0] == "не проверено"


def test_requirement_verdict_ignores_risk_heading_above_explicit_compliance():
    requirement = "без 100% предоплаты"
    report = (
        "## Финансовые риски\n\n"
        "**Риск высокой предоплаты:**\n"
        "- Без 100% предоплаты — соблюдено.\n"
    )
    verdict = _verdict_for(requirement, report)
    assert verdict[0] == "соблюдено"


def test_requirement_compliance_markdown_lists_all_requirements():
    requirements = [
        "предоплата не выше 30%",
        "штраф не выше 2%",
        "срок поставки не более 30 дней",
    ]
    report = (
        "## Правовые риски\n\n"
        "Предоплата 20% не превышает лимит 30%.\n"
        "Штраф 5% превышает лимит 2%.\n\n"
        "## Сверка с требованиями пользователя\n\n"
        "- «штраф не выше 2%» — отражено в отчёте.\n"
    )
    markdown = requirements_compliance_markdown(requirements, report)
    assert markdown.startswith("## Соответствие требованиям пользователя")
    assert "«предоплата не выше 30%»: **соблюдено**" in markdown
    assert "«штраф не выше 2%»: **нарушено**" in markdown
    assert "«срок поставки не более 30 дней»: **не проверено**" in markdown
    assert "## Сверка" not in markdown


def test_strip_requirement_sections_keeps_other_agent_sections():
    report = (
        "## Правовые риски\n\nРиск.\n\n"
        "## Сверка с требованиями пользователя\n\n- пункт\n\n"
        "## Проверка цитат\n\nЦитаты проверены.\n\n"
        "## Источники\n\n- Источник: ГК РФ, Статья 330.\n"
    )
    stripped = strip_requirement_sections(report)
    assert "## Правовые риски" in stripped
    assert "## Проверка цитат" in stripped
    assert "## Источники" in stripped
    assert "## Сверка" not in stripped
    assert "- пункт" not in stripped


def test_requirement_keys_extracts_meaningful_stems():
    keys = requirement_keys("предоплата не выше 30%")
    assert "30" in keys
    assert any("предоплат" in key for key in keys)
    assert "выше" not in keys
