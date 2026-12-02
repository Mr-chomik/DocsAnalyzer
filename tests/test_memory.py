import json

import pytest

from app.memory import DEFAULT_PROFILE, MemoryError, UserMemory


def test_default_profile_when_file_missing(tmp_path):
    memory = UserMemory(tmp_path / "user.json")
    assert memory.load() == DEFAULT_PROFILE


def test_default_profile_is_not_shared(tmp_path):
    memory = UserMemory(tmp_path / "user.json")
    profile = memory.load()
    profile["contract_requirements"].append("изменение")
    assert memory.load()["contract_requirements"] == []


def test_save_and_load_roundtrip(tmp_path):
    memory = UserMemory(tmp_path / "user.json")
    memory.save({"name": "Анна", "contract_requirements": ["предоплата не выше 30%"]})
    assert memory.load()["name"] == "Анна"


def test_add_and_remove_requirement(tmp_path):
    memory = UserMemory(tmp_path / "user.json")
    memory.add_requirement("штраф не выше 5%")
    profile = memory.add_requirement("без автопродления")
    assert profile["contract_requirements"] == ["штраф не выше 5%", "без автопродления"]
    profile = memory.remove_requirement(0)
    assert profile["contract_requirements"] == ["без автопродления"]


def test_empty_requirement_rejected(tmp_path):
    with pytest.raises(MemoryError):
        UserMemory(tmp_path / "user.json").add_requirement("   ")


def test_invalid_profile_rejected(tmp_path):
    memory = UserMemory(tmp_path / "user.json")
    with pytest.raises(MemoryError):
        memory.save({"name": 42, "contract_requirements": []})
    with pytest.raises(MemoryError):
        memory.save({"name": "", "contract_requirements": [""]})
    with pytest.raises(MemoryError):
        memory.save({"unexpected": True})


def test_corrupt_file_raises_clear_error(tmp_path):
    path = tmp_path / "user.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(MemoryError, match="повреждён"):
        UserMemory(path).load()


def test_saved_file_is_valid_json(tmp_path):
    path = tmp_path / "user.json"
    UserMemory(path).save({"name": "Анна", "contract_requirements": []})
    assert json.loads(path.read_text(encoding="utf-8"))["name"] == "Анна"
