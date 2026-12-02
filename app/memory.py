"""Долговременная память пользователя (JSON, переживает перезапуск).

Запись выполняется только через гейт подтверждений (app/confirm.py):
методы этого модуля ничего не решают про согласие пользователя.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMORY_PATH = PROJECT_ROOT / "memory" / "user.json"

DEFAULT_PROFILE = {
    "name": "",
    "contract_requirements": [],
}


class MemoryError(ValueError):
    pass


def _validate(profile) -> dict:
    if not isinstance(profile, dict):
        raise MemoryError("Профиль должен быть объектом")
    if profile.keys() - DEFAULT_PROFILE.keys():
        raise MemoryError("Неизвестное поле профиля")
    name = profile.get("name", "")
    if not isinstance(name, str):
        raise MemoryError("Имя должно быть строкой")
    requirements = profile.get("contract_requirements", [])
    if not isinstance(requirements, list) or not all(
        isinstance(item, str) and item.strip() for item in requirements
    ):
        raise MemoryError("Требования должны быть списком непустых строк")
    return {
        "name": name.strip(),
        "contract_requirements": [item.strip() for item in requirements],
    }


class UserMemory:
    """Хранилище профиля пользователя в JSON-файле."""

    def __init__(self, path: Path = MEMORY_PATH):
        self.path = Path(path)

    def load(self) -> dict:
        if not self.path.exists():
            return deepcopy(DEFAULT_PROFILE)
        try:
            profile = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MemoryError("Файл памяти повреждён; исправьте или удалите его") from exc
        return _validate(profile)

    def save(self, profile: dict) -> None:
        profile = _validate(profile)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(self.path)

    def add_requirement(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise MemoryError("Требование не может быть пустым")
        profile = self.load()
        profile["contract_requirements"].append(text.strip())
        self.save(profile)
        return profile

    def remove_requirement(self, index: int) -> dict:
        profile = self.load()
        if type(index) is not int or not 0 <= index < len(
            profile["contract_requirements"]
        ):
            raise MemoryError("Неверный номер требования")
        profile["contract_requirements"].pop(index)
        self.save(profile)
        return profile
