"""Гейт подтверждений: значимые действия выполняются только после согласия.

Проверка согласия — в коде, а не в промпте (ТЗ п. 9): вызывающий код
создаёт запрос через ConfirmationGate.request(), показывает его пользователю,
и выполняет действие только после approve(). reject() означает отказ.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class PendingAction:
    id: str
    kind: str
    payload: dict
    created_at: str


class ConfirmationGate:
    """Хранит запросы на подтверждение в памяти процесса."""

    def __init__(self, monitor=None):
        self._pending: dict[str, PendingAction] = {}
        self._monitor = monitor

    def _log(self, decision: str, action: PendingAction, **extra) -> None:
        if self._monitor is None:
            return
        self._monitor.event(
            "confirmation_decision",
            decision=decision,
            kind=action.kind,
            action_id=action.id,
            payload_keys=sorted(action.payload),
            **extra,
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def request(self, kind: str, payload: dict) -> PendingAction:
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Не указан тип действия")
        if not isinstance(payload, dict):
            raise ValueError("Payload должен быть объектом")
        action = PendingAction(
            id=uuid.uuid4().hex,
            kind=kind.strip(),
            payload=payload,
            created_at=self._now(),
        )
        self._pending[action.id] = action
        self._log("requested", action)
        return action

    def get(self, action_id: str) -> PendingAction:
        try:
            return self._pending[action_id]
        except KeyError as exc:
            raise KeyError(f"Запрос на подтверждение не найден: {action_id}") from exc

    def approve(self, action_id: str) -> PendingAction:
        action = self.get(action_id)
        del self._pending[action_id]
        self._log("approved", action)
        return action

    def reject(self, action_id: str, reason: str = "") -> PendingAction:
        action = self.get(action_id)
        del self._pending[action_id]
        rejected = PendingAction(
            id=action.id,
            kind=action.kind,
            payload={**action.payload, "rejection_reason": reason},
            created_at=action.created_at,
        )
        self._log("rejected", action, reason=reason)
        return rejected

    def pending(self) -> list[PendingAction]:
        return list(self._pending.values())
