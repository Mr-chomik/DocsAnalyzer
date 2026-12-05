from app.agents import orchestrator
from app.config import FAST_MODEL, STRONG_MODEL


def test_build_plan_uses_contract_topics_and_strong_model():
    plan = orchestrator.build_plan(
        "Проверь договор",
        "Договор поставки. Оплата авансом 100%. "
        "Поставщик: ООО «Ромашка», ИНН 7700000001.",
        ["предоплата не выше 30%"],
    )
    assert plan["model"] == "strong"
    assert "поставка товар" in plan["topics"]
    assert "оплата аванс предоплата расчет" in plan["topics"]
    legal, finance = plan["tasks"]
    assert legal["agent"] == "legal"
    assert finance["agent"] == "finance"
    assert legal["model"] == finance["model"] == "strong"
    assert "поставка товар" in legal["instruction"]
    assert "MCP" in finance["instruction"]
    assert "Учесть требования пользователя" in finance["instruction"]


def test_build_plan_for_short_query_without_contract_uses_fast_model():
    plan = orchestrator.build_plan("Привет")
    assert plan["model"] == "fast"
    assert plan["topics"] == []
    assert {task["agent"] for task in plan["tasks"]} == {"legal", "finance"}
    assert all(task["model"] == "fast" for task in plan["tasks"])
    assert "MCP" not in plan["tasks"][1]["instruction"]


def test_resolve_model_maps_plan_levels():
    assert orchestrator.resolve_model("fast") == FAST_MODEL
    assert orchestrator.resolve_model("strong") == STRONG_MODEL
    assert orchestrator.resolve_model(None) == STRONG_MODEL
    assert orchestrator.resolve_model("unknown") == STRONG_MODEL


def test_plan_to_markdown_lists_models_and_instructions():
    plan = orchestrator.build_plan("Проверь договор", "Договор поставки.")
    text = orchestrator.plan_to_markdown(plan)
    assert "# План анализа" in text
    assert "legal (strong)" in text
    assert "finance (strong)" in text
    assert "поставка товар" in text
