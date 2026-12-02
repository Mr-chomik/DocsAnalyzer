import pytest

from app.confirm import ConfirmationGate


def test_request_creates_pending_action():
    gate = ConfirmationGate()
    action = gate.request("memory_write", {"requirement": "без предоплаты"})
    assert action.id
    assert gate.pending() == [action]


def test_approve_returns_action_and_removes_it():
    gate = ConfirmationGate()
    action = gate.request("memory_write", {"requirement": "без предоплаты"})
    approved = gate.approve(action.id)
    assert approved is action
    assert gate.pending() == []


def test_reject_keeps_reason_and_removes_action():
    gate = ConfirmationGate()
    action = gate.request("memory_write", {"requirement": "без предоплаты"})
    rejected = gate.reject(action.id, reason="передумал")
    assert rejected.payload["rejection_reason"] == "передумал"
    assert gate.pending() == []


def test_unknown_action_id_raises():
    with pytest.raises(KeyError):
        ConfirmationGate().approve("missing")


def test_invalid_kind_or_payload_rejected():
    gate = ConfirmationGate()
    with pytest.raises(ValueError):
        gate.request("", {})
    with pytest.raises(ValueError):
        gate.request("memory_write", "not-a-dict")
