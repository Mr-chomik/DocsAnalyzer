import pytest

from app.workspace import (
    DOC_FINANCE,
    DOC_PLAN,
    DOC_REPORT,
    Workspace,
)


def test_write_and_read_roundtrip(tmp_path):
    workspace = Workspace("dialog-1", root=tmp_path)
    workspace.write(DOC_PLAN, "# План\n")
    assert workspace.read(DOC_PLAN) == "# План\n"
    assert workspace.exists(DOC_PLAN)


def test_write_creates_dialog_directory(tmp_path):
    workspace = Workspace("dialog-1", root=tmp_path)
    workspace.write(DOC_REPORT, "отчёт")
    assert (tmp_path / "dialog-1" / "report.md").exists()


def test_unknown_document_name_rejected(tmp_path):
    with pytest.raises(ValueError, match="Неизвестный документ"):
        Workspace("dialog-1", root=tmp_path).write("hack", "x")


def test_invalid_dialog_id_rejected(tmp_path):
    with pytest.raises(ValueError, match="идентификатор"):
        Workspace("../escape", root=tmp_path)


def test_dialogs_are_isolated(tmp_path):
    first = Workspace("dialog-1", root=tmp_path)
    second = Workspace("dialog-2", root=tmp_path)
    first.write(DOC_FINANCE, "первый")
    assert second.read(DOC_FINANCE) is None


def test_files_lists_written_documents(tmp_path):
    workspace = Workspace("dialog-1", root=tmp_path)
    workspace.write(DOC_PLAN, "план")
    workspace.write(DOC_REPORT, "отчёт")
    assert workspace.files() == ["plan.md", "report.md"]
