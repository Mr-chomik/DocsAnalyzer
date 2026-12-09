"""Тесты бесплатной входной проверки запросов (без вызовов LLM)."""

from app.intake import check_request


def test_out_of_scope_action_is_refused():
    decision = check_request("Напиши код на Python")
    assert decision.action == "refuse"
    assert decision.kind == "out_of_scope"
    assert decision.reason == "unsupported_action"


def test_out_of_scope_topic_is_refused():
    decision = check_request("Какая сегодня погода?")
    assert decision.action == "refuse"
    assert decision.reason == "unsupported_topic"


def test_out_of_scope_topic_does_not_hide_contract_request():
    decision = check_request("Проверь инвестиционный договор")
    assert decision.action == "allow"


def test_contract_topic_is_allowed():
    decision = check_request("Что такое неустойка по договору поставки?")
    assert decision.action == "allow"
    assert decision.kind == "in_scope"


def test_document_request_without_file_needs_clarification():
    decision = check_request("Проверь этот договор и найди риски")
    assert decision.action == "clarify"
    assert decision.kind == "needs_contract"
    assert decision.reason == "document_without_file"


def test_document_request_with_file_is_allowed():
    decision = check_request("Проверь этот договор", has_contract=True)
    assert decision.action == "allow"


def test_theoretical_document_question_does_not_need_file():
    decision = check_request(
        "Какие риски обычно бывают в договоре поставки?"
    )
    assert decision.action == "allow"


def test_vague_request_is_clarified():
    decision = check_request("Помоги разобраться")
    assert decision.action == "clarify"
    assert decision.kind == "unclear"


def test_greeting_gets_capabilities():
    decision = check_request("привет")
    assert decision.action == "clarify"
    assert decision.kind == "capabilities"


def test_casual_question_gets_capabilities():
    decision = check_request("Как дела?")
    assert decision.action == "clarify"
    assert decision.kind == "capabilities"
    assert "анализировать договоры" in decision.message


def test_attached_contract_allows_short_follow_up():
    decision = check_request("А что тут не так?", has_contract=True)
    assert decision.action == "allow"
    assert decision.reason == "contract_attached"


def test_drafting_contract_is_refused():
    decision = check_request("Составь договор поставки")
    assert decision.action == "refuse"
    assert decision.reason == "unsupported_action"
