"""Streamlit-интерфейс DocsAnalyzer: чат, диалоги, источники, подтверждения.

Запуск: streamlit run app/ui.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Streamlit запускает файл как скрипт из app/, поэтому корень проекта
# нужно добавить в sys.path до импорта пакета app.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.config import build_client
from app.main import run_pipeline
from app.memory import UserMemory
from app.pdf import PdfError, extract_pdf_text
from app.workspace import WORKSPACE_ROOT

SOURCE_RE = re.compile(r"Источник:\s*(.+)")


def _dialog_ids() -> list[str]:
    if not WORKSPACE_ROOT.exists():
        return []
    return sorted(path.name for path in WORKSPACE_ROOT.iterdir() if path.is_dir())


def _collect_sources(report: str) -> list[str]:
    sources: list[str] = []
    for line in report.splitlines():
        match = SOURCE_RE.search(line)
        if not match:
            continue
        value = match.group(1).strip().rstrip(".")
        if value and value not in sources:
            sources.append(value)
    return sources


def _render_sources(report: str) -> None:
    sources = _collect_sources(report)
    with st.expander("Источники"):
        if sources:
            for item in sources:
                st.write(f"- {item}")
        else:
            st.caption("В корпусе не найдено норм, подтверждающих выводы.")


@st.cache_resource
def _model_client():
    try:
        return build_client(), None
    except RuntimeError as exc:
        return None, str(exc)


def main() -> None:
    st.set_page_config(page_title="DocsAnalyzer", page_icon="📄", layout="wide")
    st.title("DocsAnalyzer — анализ договоров с ИИ-агентами")

    client, client_error = _model_client()
    if client_error:
        st.warning(
            f"LLM-клиент не настроен: {client_error}. "
            "Будет показан только поиск по нормативным источникам."
        )

    memory = UserMemory()
    try:
        profile = memory.load()
    except ValueError as exc:
        st.error(f"Память недоступна: {exc}")
        profile = {"name": "", "contract_requirements": []}

    with st.sidebar:
        st.header("Диалоги")
        dialogs = _dialog_ids()
        if st.button("Новый диалог", use_container_width=True):
            st.session_state["dialog_id"] = f"dialog-{len(dialogs) + 1}"
        options = dialogs or [st.session_state.get("dialog_id", "dialog-1")]
        dialog_id = st.selectbox("Диалог", options)
        st.session_state["dialog_id"] = dialog_id

        st.header("Память пользователя")
        st.write(f"Имя: {profile.get('name') or '—'}")
        requirements = profile.get("contract_requirements") or []
        if requirements:
            for item in requirements:
                st.write(f"- {item}")
        else:
            st.caption("Требования к договорам пока не заданы")
        st.caption("Редактирование и подтверждение записи — задача 13.")

    uploaded = st.file_uploader("Договор (PDF, текстовый слой)", type=["pdf"])
    query = st.text_area(
        "Запрос",
        value="Проверь договор и найди юридические и финансовые риски",
        height=90,
    )

    if st.button("Запустить анализ", type="primary"):
        contract_text = ""
        if uploaded is not None:
            try:
                contract_text = extract_pdf_text(uploaded)
            except PdfError as exc:
                st.error(str(exc))
                st.stop()

        with st.spinner("Агенты работают…"):
            try:
                result = run_pipeline(
                    dialog_id, query, contract_text, client=client
                )
            except Exception as exc:  # noqa: BLE001 - UI не должен падать молча
                st.error(f"Пайплайн завершился с ошибкой: {exc}")
                st.stop()

        if result.status == "blocked":
            st.error("Анализ отклонён safety-агентом.")
            for note in result.notes:
                st.write(f"- {note}")
            for verdict in result.safety:
                if verdict["verdict"] != "safe":
                    st.write(
                        f"- {verdict['source']}: {verdict['verdict']} — {verdict['reason']}"
                    )
        else:
            st.success(
                "Анализ завершён."
                if result.status == "ok"
                else "Анализ завершён с замечаниями."
            )
            st.markdown(result.report)
            _render_sources(result.report)
            for note in result.notes:
                st.warning(note)


if __name__ == "__main__":
    main()
