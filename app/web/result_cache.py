"""Кэш готовых отчётов для повторных запросов в рамках диалога.

Кэш работает в памяти процесса и не является хранилищем: после перезапуска
он пуст. Ключ включает диалог, нормализованный запрос, хэш текста договора и
требования пользователя, поэтому изменение любого из них даёт новый запуск.
Найденный отчёт восстанавливает файлы workspace и не вызывает модели.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from app.workspace import FILENAMES, DOC_REPORT, Workspace


@dataclass(frozen=True)
class CachedRun:
    """Сохранённый результат пайплайна и документы его рабочей области."""

    result: Any
    documents: dict[str, str]


class ResultCache:
    """Потокобезопасный LRU-кэш успешных запусков пайплайна."""

    def __init__(self, max_entries: int = 32):
        if max_entries <= 0:
            raise ValueError("max_entries должен быть положительным")
        self._max_entries = max_entries
        self._items: OrderedDict[str, CachedRun] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(
        dialog_id: str,
        query: str,
        contract_text: str,
        memory_profile: dict | None = None,
    ) -> str:
        """Ключ повторного запроса: диалог, запрос, договор и требования."""
        normalized = " ".join(
            (query or "").lower().replace("ё", "е").split()
        )
        contract_hash = hashlib.sha256(
            (contract_text or "").encode("utf-8")
        ).hexdigest()
        requirements = (memory_profile or {}).get("contract_requirements") or []
        requirements_hash = hashlib.sha256(
            json.dumps(
                list(requirements), ensure_ascii=False, sort_keys=True
            ).encode("utf-8")
        ).hexdigest()[:16]
        return "\x00".join(
            (dialog_id, normalized, contract_hash, requirements_hash)
        )

    def get(self, key: str) -> CachedRun | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            self._items.move_to_end(key)
            return item

    def put(
        self,
        key: str,
        result: Any,
        dialog_id: str,
    ) -> None:
        """Сохраняет успешный результат и снимок файлов workspace."""
        documents = self.snapshot(dialog_id)
        if DOC_REPORT not in documents and getattr(result, "report", ""):
            Workspace(dialog_id).write(DOC_REPORT, result.report)
            documents = self.snapshot(dialog_id)
        with self._lock:
            self._items[key] = CachedRun(
                result=result, documents=dict(documents)
            )
            self._items.move_to_end(key)
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)

    def restore(self, dialog_id: str, item: CachedRun) -> None:
        """Возвращает документы кэшированного запуска в workspace диалога."""
        workspace = Workspace(dialog_id)
        for name, content in item.documents.items():
            workspace.write(name, content)

    def drop_dialog(self, dialog_id: str) -> None:
        """Удаляет все записи диалога (например, при удалении чата)."""
        prefix = dialog_id + "\x00"
        with self._lock:
            for key in [name for name in self._items if name.startswith(prefix)]:
                self._items.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    @staticmethod
    def snapshot(dialog_id: str) -> dict[str, str]:
        """Читает все известные markdown-документы рабочей области."""
        workspace = Workspace(dialog_id)
        documents: dict[str, str] = {}
        for name in FILENAMES:
            content = workspace.read(name)
            if content is not None:
                documents[name] = content
        return documents
