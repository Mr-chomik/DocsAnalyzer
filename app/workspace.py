"""Рабочая область диалога: обмен агентов markdown-файлами.

Контракт файлов (SDD §8):
  plan.md    — план задач и выбранные модели (пишет orchestrator)
  legal.md   — юридический анализ (пишет legal)
  finance.md — финансовый анализ (пишет financial)
  safety.md  — вердикты safety-агента
  report.md  — итоговый отчёт (пишет orchestrator после агрегации)
"""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT / "workspace"

DOC_PLAN = "plan"
DOC_LEGAL = "legal"
DOC_FINANCE = "finance"
DOC_REPORT = "report"
DOC_SAFETY = "safety"

FILENAMES = {
    DOC_PLAN: "plan.md",
    DOC_LEGAL: "legal.md",
    DOC_FINANCE: "finance.md",
    DOC_REPORT: "report.md",
    DOC_SAFETY: "safety.md",
}

_DIALOG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class Workspace:
    """Файловая рабочая область одного диалога."""

    def __init__(self, dialog_id: str, root: Path | None = None):
        if not _DIALOG_ID_RE.fullmatch(dialog_id or ""):
            raise ValueError("Некорректный идентификатор диалога")
        self.dialog_id = dialog_id
        self.path = Path(root or WORKSPACE_ROOT) / dialog_id

    @staticmethod
    def _filename(name: str) -> str:
        if name not in FILENAMES:
            raise ValueError(f"Неизвестный документ рабочей области: {name}")
        return FILENAMES[name]

    def write(self, name: str, content: str) -> Path:
        if not isinstance(content, str):
            raise ValueError("Содержимое должно быть строкой")
        target = self.path / self._filename(name)
        self.path.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read(self, name: str) -> str | None:
        target = self.path / self._filename(name)
        if not target.exists():
            return None
        return target.read_text(encoding="utf-8")

    def exists(self, name: str) -> bool:
        return (self.path / self._filename(name)).exists()

    def remove(self, name: str) -> bool:
        """Удаляет документ рабочей области; отсутствие файла не ошибка."""
        target = self.path / self._filename(name)
        try:
            target.unlink()
        except FileNotFoundError:
            return False
        return True

    def files(self) -> list[str]:
        if not self.path.exists():
            return []
        return sorted(p.name for p in self.path.glob("*.md"))
