import os
import re
import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.workspace as workspace_module
import app.web.utils as web_utils
from app.extract import DocumentText
from app.main import PipelineResult
from app.memory import UserMemory
from app.ocr import OcrError
from app.web.jobs import JobManager
from app.web.result_cache import ResultCache
from app.web.server import create_app
from app.web.utils import (
    combine_contract_text,
    contract_limit_warning,
    dialog_date_group,
    dialogue_report,
    parse_sources,
    render_markdown,
)

REPORT = (
    "# Итоговый отчёт\n\n"
    "## Юридические риски\n\n"
    "Срок оплаты завышен.\n\n"
    "Источник: ГК РФ, статья 309, страница 12\n"
    "Источник: ГК РФ, статья 309, страница 12\n"
)


@pytest.fixture
def web(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(workspace_module, "WORKSPACE_ROOT", root)
    monkeypatch.setattr(web_utils, "WORKSPACE_ROOT", root)

    memory = UserMemory(tmp_path / "user.json")
    calls = {"count": 0, "contracts": [], "queries": []}

    def runner(
        dialog_id,
        query,
        contract_text="",
        *,
        monitor=None,
        client=None,
        **kwargs,
    ):
        calls["count"] += 1
        calls["contracts"].append(contract_text)
        calls["queries"].append(query)
        if "boom" in query:
            raise RuntimeError("тестовая ошибка пайплайна")
        if "inject" in query:
            return PipelineResult(
                status="blocked",
                safety=[
                    {
                        "source": "user_message",
                        "verdict": "suspicious",
                        "reason": "промпт-инъекция",
                    }
                ],
                notes=["Запрос содержит признаки промпт-инъекции и отклонён."],
                metrics={"elapsed_seconds": 0.1, "total_tokens": 1, "cost_rub": 0},
            )
        if "block-contract" in query:
            return PipelineResult(
                status="blocked",
                safety=[
                    {
                        "source": "contract",
                        "verdict": "suspicious",
                        "reason": "в договоре найдена промпт-инъекция",
                    }
                ],
                notes=["Анализ договора остановлен safety-агентом."],
                metrics={"elapsed_seconds": 0.1, "total_tokens": 1, "cost_rub": 0},
            )
        workspace_module.Workspace(dialog_id).write("report", REPORT)
        return PipelineResult(
            status="ok",
            report=REPORT,
            plan={
                "source": "heuristic",
                "model": "fast",
                "tasks": [
                    {
                        "agent": "legal",
                        "model": "fast",
                        "instruction": "Проверить сроки оплаты",
                    }
                ],
                "topics": ["оплата"],
            },
            safety=[
                {
                    "source": "user_message",
                    "verdict": "safe",
                    "reason": "нет инъекций",
                }
            ],
            notes=[],
            metrics={
                "elapsed_seconds": 1.2,
                "total_tokens": 100,
                "cost_rub": 0.05,
                "calls": 1,
                "errors": 0,
                "unknown_usage_calls": 0,
                "by_model": {
                    "aliceai-llm-flash": {
                        "calls": 1,
                        "prompt_tokens": 60,
                        "completion_tokens": 40,
                        "cost_rub": 0.05,
                    }
                },
            },
        )

    jobs = JobManager(
        runner=runner,
        log_path=tmp_path / "events.jsonl",
        cache=ResultCache(),
    )
    app = create_app(client=None, memory=memory, jobs=jobs)
    namespace = SimpleNamespace(
        client=TestClient(app),
        memory=memory,
        root=root,
        jobs=jobs,
        app=app,
        calls=calls,
    )
    yield namespace

    # Дожидаемся фоновых задач, пока workspace ещё указывает на tmp_path:
    # иначе их on_complete может записать метрики в реальный workspace.
    deadline = time.time() + 5
    while time.time() < deadline:
        with jobs._lock:
            active = any(
                job.status in {"queued", "running"}
                for job in jobs._jobs.values()
            )
        if not active:
            break
        time.sleep(0.05)


def _create_dialog(client) -> str:
    response = client.post("/dialogs", follow_redirects=False)
    assert response.status_code == 303
    return response.headers["location"].rsplit("/", 1)[-1]


def _job_id(html: str) -> str:
    match = re.search(r"/jobs/([0-9a-f]+)", html)
    assert match, html[:400]
    return match.group(1)


def _wait_job(client, job_id: str, dialog_id: str, marker: str, timeout: float = 5):
    deadline = time.time() + timeout
    response = None
    while time.time() < deadline:
        response = client.get(
            f"/jobs/{job_id}", params={"dialog_id": dialog_id}
        )
        if marker in response.text:
            return response
        time.sleep(0.05)
    assert response is not None
    return response


def test_landing_opens_new_dialog(web):
    response = web.client.get("/")
    assert response.status_code == 200
    assert "DocsAnalyzer" in response.text
    assert "Новый диалог" in response.text
    assert "/static/css/app.css" in response.text
    assert "Чем помочь с договором?" in response.text


def test_static_assets_use_relative_urls(web):
    """Абсолютные http:// ссылки ломают страницу за TLS-прокси (Codespaces)."""
    response = web.client.get("/")
    assert response.status_code == 200
    assert 'href="/static/css/app.css?v=' in response.text
    assert 'src="/static/js/htmx.min.js"' in response.text
    assert 'src="/static/js/app.js?v=' in response.text
    assert "http://testserver/static/" not in response.text
    css = web.client.get("/static/css/app.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]


def test_toasts_auto_dismiss_oob_swaps(web):
    js = web.client.get("/static/js/app.js")
    assert js.status_code == 200
    assert "MutationObserver" in js.text
    assert "TOAST_DURATION_MS" in js.text
    assert "TOAST_ERROR_DURATION_MS" in js.text
    assert "observeToasts()" in js.text


def test_healthz(web):
    response = web.client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_create_dialog_redirects_to_page(web):
    dialog_id = _create_dialog(web.client)
    page = web.client.get(f"/dialogs/{dialog_id}")
    assert page.status_code == 200
    assert dialog_id in page.text
    assert "Чем помочь с договором?" in page.text


def test_dialog_date_group_labels():
    now = datetime(2026, 12, 10, 12, 0)
    assert dialog_date_group(now, now) == "Сегодня"
    assert dialog_date_group(now - timedelta(days=1), now) == "Вчера"
    assert (
        dialog_date_group(now - timedelta(days=3), now)
        == "Предыдущие 7 дней"
    )
    assert (
        dialog_date_group(now - timedelta(days=12), now)
        == "Предыдущие 30 дней"
    )
    assert dialog_date_group(now - timedelta(days=35), now) == "Ноябрь 2026"


def test_sidebar_groups_dialogs_by_date(web):
    now = datetime.now()
    for name, days in (
        ("today-chat", 0),
        ("yesterday-chat", 1),
        ("week-chat", 3),
    ):
        path = web.root / name
        path.mkdir()
        report = path / "report.md"
        report.write_text("# Отчёт\n", encoding="utf-8")
        stamp = (now - timedelta(days=days)).timestamp()
        os.utime(report, (stamp, stamp))
        os.utime(path, (stamp, stamp))

    page = web.client.get("/dialogs/today-chat")
    assert page.status_code == 200
    assert "Сегодня" in page.text
    assert "Вчера" in page.text
    assert "Предыдущие 7 дней" in page.text
    assert "<details" in page.text
    assert 'data-group="Сегодня"' in page.text
    assert 'data-group="Вчера"' in page.text


def test_invalid_dialog_id_returns_404(web):
    assert web.client.get("/dialogs/bad%20id").status_code == 404


def test_composer_shows_attachment_preview(web):
    dialog_id = _create_dialog(web.client)
    page = web.client.get(f"/dialogs/{dialog_id}")
    assert "data-file-preview" in page.text
    assert "data-file-template" in page.text
    assert "data-file-remove" in page.text
    assert 'data-max-files="3"' in page.text
    assert "multiple" in page.text
    assert "не более 3 PDF" in page.text
    assert "data-file-type" in page.text
    assert "image/png" in page.text
    assert "PDF не выбран" not in page.text


def test_combine_contract_text_keeps_single_document_as_is():
    assert combine_contract_text([("договор.pdf", "  текст  ")]) == "  текст  "


def test_combine_contract_text_marks_multiple_documents():
    combined = combine_contract_text(
        [("a.pdf", "Первый"), ("b.pdf", "Второй")]
    )
    assert "=== Документ: a.pdf ===" in combined
    assert "=== Документ: b.pdf ===" in combined
    assert combined.index("Первый") < combined.index("Второй")


def test_upload_three_contracts_starts_one_job(web, monkeypatch):
    def fake_extract(data, filename):
        return DocumentText(text="Текст " + data.decode("utf-8"))

    monkeypatch.setattr("app.web.server.extract_document_text", fake_extract)
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Сравни условия трёх договоров"},
        files=[
            ("contract", ("a.pdf", b"AAA", "application/pdf")),
            ("contract", ("b.pdf", b"BBB", "application/pdf")),
            ("contract", ("c.pdf", b"CCC", "application/pdf")),
        ],
    )
    assert response.status_code == 200
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        assert name in response.text
    assert response.text.count('class="chip chip-file"') == 3
    _wait_job(
        client, _job_id(response.text), dialog_id, "msg-assistant"
    )
    combined = web.calls["contracts"][-1]
    assert "=== Документ: a.pdf ===" in combined
    assert "=== Документ: b.pdf ===" in combined
    assert "=== Документ: c.pdf ===" in combined
    assert "AAA" in combined and "BBB" in combined and "CCC" in combined


def test_more_than_three_contracts_is_rejected(web):
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь договоры"},
        files=[
            ("contract", (f"{index}.pdf", b"data", "application/pdf"))
            for index in range(1, 5)
        ],
    )
    assert response.status_code == 200
    assert "не более 3 PDF" in response.text
    assert "/jobs/" not in response.text
    for index in range(1, 5):
        assert f"{index}.pdf" in response.text
    assert web.calls["count"] == 0


def test_dialog_page_restores_running_job_after_reentry(web):
    client = web.client
    dialog_id = _create_dialog(client)
    release = threading.Event()
    original_runner = web.jobs._runner
    job_id = None

    def slow_runner(
        dialog_id,
        query,
        contract_text="",
        *,
        monitor=None,
        client=None,
        **kwargs,
    ):
        release.wait(5)
        return PipelineResult(
            status="ok",
            report=REPORT,
            metrics={"elapsed_seconds": 0.1},
        )

    web.jobs._runner = slow_runner
    try:
        response = client.post(
            f"/dialogs/{dialog_id}/analyze",
            data={
                "query": (
                    "Какие юридические риски обычно бывают "
                    "в договоре поставки?"
                )
            },
        )
        job_id = _job_id(response.text)
        page = client.get(f"/dialogs/{dialog_id}")

        assert "Агенты работают" in page.text
        assert f"/jobs/{job_id}" in page.text
        assert "dialog-status" not in page.text
        assert "Проверка безопасности" in page.text
    finally:
        release.set()
        web.jobs._runner = original_runner

    _wait_job(client, job_id, dialog_id, "msg-assistant")


def test_analyze_starts_job_and_returns_report(web):
    client = web.client
    dialog_id = _create_dialog(client)

    query = "Какие юридические риски обычно бывают в договоре поставки?"
    response = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": query},
    )
    assert response.status_code == 200
    assert query in response.text
    job_id = _job_id(response.text)

    deadline = time.time() + 5
    done = None
    while time.time() < deadline:
        done = client.get(f"/jobs/{job_id}", params={"dialog_id": dialog_id})
        if "msg-assistant" in done.text:
            break
        time.sleep(0.05)

    assert done is not None
    assert "msg-assistant" in done.text
    assert "Срок оплаты завышен" in done.text
    assert "Источник" in done.text
    # контекст обновляется OOB-фрагментом
    assert "Источники отчёта" in done.text
    assert "ГК РФ" in done.text

    page = client.get(f"/dialogs/{dialog_id}")
    assert query in page.text
    assert "Срок оплаты завышен" in page.text


def test_repeated_query_uses_cached_report(web):
    client = web.client
    dialog_id = _create_dialog(client)
    query = "Какие юридические риски обычно бывают в договоре поставки?"

    first = client.post(f"/dialogs/{dialog_id}/analyze", data={"query": query})
    _wait_job(client, _job_id(first.text), dialog_id, "msg-assistant")
    assert web.calls["count"] == 1

    second = client.post(f"/dialogs/{dialog_id}/analyze", data={"query": query})
    done = _wait_job(client, _job_id(second.text), dialog_id, "кэш")

    assert web.calls["count"] == 1
    assert "Срок оплаты завышен" in done.text
    assert "Повторный запрос" in done.text


def test_different_query_is_not_served_from_cache(web):
    client = web.client
    dialog_id = _create_dialog(client)
    first_query = "Какие юридические риски обычно бывают в договоре поставки?"
    second_query = "Какие условия оплаты обычно бывают в договоре?"

    first = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": first_query}
    )
    _wait_job(client, _job_id(first.text), dialog_id, "msg-assistant")

    second = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": second_query}
    )
    _wait_job(client, _job_id(second.text), dialog_id, "msg-assistant")

    assert web.calls["count"] == 2


def test_job_error_is_rendered(web):
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": "Оцени риски, boom"}
    )
    done = _wait_job(client, _job_id(response.text), dialog_id, "banner-error")
    assert "тестовая ошибка пайплайна" in done.text
    assert "status-error" in done.text


def test_blocked_result_is_rendered(web):
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": "Оцени риски, inject"}
    )
    done = _wait_job(client, _job_id(response.text), dialog_id, "banner-block")
    assert "Анализ остановлен safety-агентом" in done.text
    assert "status-blocked" in done.text


def test_blocked_contract_clears_cache_and_analysis_documents(web, monkeypatch):
    monkeypatch.setattr(
        "app.web.server.extract_document_text",
        lambda data, filename: DocumentText(text="ТЕКСТ ДОГОВОРА"),
    )
    client = web.client
    dialog_id = _create_dialog(client)
    client.post(
        f"/dialogs/{dialog_id}/rename", data={"title": "Договор поставки"}
    )

    first = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь договор"},
        files={"contract": ("dogovor.pdf", b"data", "application/pdf")},
    )
    _wait_job(client, _job_id(first.text), dialog_id, "msg-assistant")
    workspace = workspace_module.Workspace(dialog_id)
    assert workspace.exists("report")
    assert web.calls["contracts"][-1] == "ТЕКСТ ДОГОВОРА"

    blocked = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь договор, block-contract"},
    )
    done = _wait_job(client, _job_id(blocked.text), dialog_id, "banner-block")
    assert "Анализ остановлен safety-агентом" in done.text
    for name in ("plan", "legal", "finance", "report", "safety"):
        assert not workspace.exists(name)

    panel = client.get(
        f"/dialogs/{dialog_id}/panel", params={"tab": "monitoring"}
    )
    assert re.search(r"Запуски</span>\s*<strong>2</strong>", panel.text)
    assert "0.05 ₽" in panel.text

    # Перезапуск процесса: отчёта и плана уже нет, но диалог виден по истории.
    reopened = TestClient(
        create_app(
            client=None, memory=web.memory, jobs=JobManager(cache=ResultCache())
        )
    )
    page = reopened.get(f"/dialogs/{dialog_id}")
    assert "Проверь договор, block-contract" in page.text
    assert "Анализ остановлен safety-агентом" in page.text
    assert "Договор поставки" in page.text

    # Следующий вопрос без файла не должен снова брать заблокированный договор.
    follow = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Что такое неустойка по договору поставки?"},
    )
    _wait_job(client, _job_id(follow.text), dialog_id, "msg-assistant")
    assert web.calls["contracts"][-1] == ""

    # Новый файл снова принимается и анализируется.
    monkeypatch.setattr(
        "app.web.server.extract_document_text",
        lambda data, filename: DocumentText(text="НОВЫЙ ДОГОВОР"),
    )
    fresh = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь новый договор"},
        files={"contract": ("new.pdf", b"new", "application/pdf")},
    )
    _wait_job(client, _job_id(fresh.text), dialog_id, "msg-assistant")
    assert web.calls["contracts"][-1] == "НОВЫЙ ДОГОВОР"
    assert workspace.exists("report")


def test_blocked_user_message_keeps_contract_for_follow_up(web, monkeypatch):
    monkeypatch.setattr(
        "app.web.server.extract_document_text",
        lambda data, filename: DocumentText(text="ТЕКСТ ДОГОВОРА"),
    )
    client = web.client
    dialog_id = _create_dialog(client)

    first = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь договор"},
        files={"contract": ("dogovor.pdf", b"data", "application/pdf")},
    )
    _wait_job(client, _job_id(first.text), dialog_id, "msg-assistant")
    workspace = workspace_module.Workspace(dialog_id)
    assert workspace.exists("report")

    blocked = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": "Оцени риски, inject"}
    )
    _wait_job(client, _job_id(blocked.text), dialog_id, "banner-block")
    assert web.calls["contracts"][-1] == "ТЕКСТ ДОГОВОРА"
    assert not workspace.exists("report")

    # Сообщение заблокировано, но сам договор безопасен и остаётся в кэше.
    follow = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Что такое неустойка по договору поставки?"},
    )
    _wait_job(client, _job_id(follow.text), dialog_id, "msg-assistant")
    assert web.calls["contracts"][-1] == "ТЕКСТ ДОГОВОРА"
    assert workspace.exists("report")


def test_pipeline_error_keeps_contract_and_drops_cached_report(web, monkeypatch):
    monkeypatch.setattr(
        "app.web.server.extract_document_text",
        lambda data, filename: DocumentText(text="ТЕКСТ ДОГОВОРА"),
    )
    client = web.client
    dialog_id = _create_dialog(client)
    query = "Какие юридические риски обычно бывают в договоре поставки?"

    first = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": query},
        files={"contract": ("dogovor.pdf", b"data", "application/pdf")},
    )
    _wait_job(client, _job_id(first.text), dialog_id, "msg-assistant")
    workspace = workspace_module.Workspace(dialog_id)
    assert workspace.exists("report")

    cached = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": query}
    )
    _wait_job(client, _job_id(cached.text), dialog_id, "кэш")
    assert web.calls["count"] == 1

    error = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": "Оцени риски, boom"}
    )
    done = _wait_job(client, _job_id(error.text), dialog_id, "banner-error")
    assert "тестовая ошибка пайплайна" in done.text
    for name in ("plan", "legal", "finance", "report", "safety"):
        assert not workspace.exists(name)

    panel = client.get(
        f"/dialogs/{dialog_id}/panel", params={"tab": "monitoring"}
    )
    assert "0.05 ₽" in panel.text

    # Кэш отчёта сброшен, а безопасный договор сохранён: запрос идёт заново.
    again = client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": query}
    )
    _wait_job(client, _job_id(again.text), dialog_id, "msg-assistant")
    assert web.calls["count"] == 3
    assert web.calls["contracts"][-1] == "ТЕКСТ ДОГОВОРА"
    assert workspace.exists("report")


def test_analyze_requires_query(web):
    dialog_id = _create_dialog(web.client)
    response = web.client.post(f"/dialogs/{dialog_id}/analyze", data={"query": "  "})
    assert "Опишите, что нужно проверить" in response.text
    assert "/jobs/" not in response.text


def test_out_of_scope_request_is_refused_without_job(web):
    dialog_id = _create_dialog(web.client)
    response = web.client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Напиши код на Python для парсинга PDF"},
    )
    assert response.status_code == 200
    assert "вне области DocsAnalyzer" in response.text
    assert "reply-note" in response.text
    assert "banner-warn" not in response.text
    assert "/jobs/" not in response.text


def test_document_request_without_file_asks_to_attach(web):
    dialog_id = _create_dialog(web.client)
    response = web.client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь этот договор и найди риски"},
    )
    assert response.status_code == 200
    assert "Нужен текст договора" in response.text
    assert "Прикрепите файл" in response.text
    assert "/jobs/" not in response.text


def test_theoretical_request_without_file_starts_job(web):
    dialog_id = _create_dialog(web.client)
    response = web.client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Что такое неустойка по договору поставки?"},
    )
    assert response.status_code == 200
    assert "/jobs/" in response.text


def test_small_talk_does_not_start_job(web):
    dialog_id = _create_dialog(web.client)
    response = web.client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": "привет"}
    )
    assert "Чем я могу помочь" in response.text
    assert "/jobs/" not in response.text


def test_casual_small_talk_does_not_start_job(web):
    dialog_id = _create_dialog(web.client)
    response = web.client.post(
        f"/dialogs/{dialog_id}/analyze", data={"query": "Как дела?"}
    )
    assert "Я помогаю анализировать договоры" in response.text
    assert "reply-note" in response.text
    assert "banner-warn" not in response.text
    assert "+00:00" not in response.text
    assert "/jobs/" not in response.text


def test_upload_broken_pdf_reports_error(web):
    dialog_id = _create_dialog(web.client)
    response = web.client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь договор"},
        files={"contract": ("scan.pdf", b"not a pdf at all", "application/pdf")},
    )
    assert response.status_code == 200
    assert "scan.pdf" in response.text
    assert "PDF" in response.text
    assert "/jobs/" not in response.text


def test_contract_limit_warning_text():
    from app.config import MAX_CONTRACT_CHARS

    assert contract_limit_warning("короткий договор") is None
    text = contract_limit_warning("x" * (MAX_CONTRACT_CHARS + 1))
    assert "24 000" in text
    assert "первые 24 000" in text


def test_long_contract_shows_limit_warning(web, monkeypatch):
    from app.config import MAX_CONTRACT_CHARS

    long_text = "Договор поставки. " * (MAX_CONTRACT_CHARS // 10 + 10)
    monkeypatch.setattr(
        "app.web.server.extract_document_text",
        lambda data, filename: DocumentText(text=long_text),
    )
    dialog_id = _create_dialog(web.client)
    response = web.client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь договор"},
        files={"contract": ("long.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert response.status_code == 200
    assert "banner-warn" in response.text
    assert "Договор длиннее лимита" in response.text
    assert "первые 24 000" in response.text


def test_scan_upload_shows_ocr_banner_and_keeps_note(web, monkeypatch):
    note = "«scan.png»: изображение распознано через Yandex Vision OCR."
    monkeypatch.setattr(
        "app.web.server.extract_document_text",
        lambda data, filename: DocumentText(
            text="Распознанный текст скана",
            ocr_used=True,
            ocr_pages=1,
            pages_total=1,
            note=note,
        ),
    )
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь скан договора"},
        files={"contract": ("scan.png", b"fake-image", "image/png")},
    )
    assert response.status_code == 200
    assert "banner-info" in response.text
    assert "Скан распознан" in response.text
    assert "Yandex Vision OCR" in response.text
    assert "scan.png" in response.text
    _wait_job(client, _job_id(response.text), dialog_id, "msg-assistant")

    page = client.get(f"/dialogs/{dialog_id}")
    assert note in page.text
    assert web.calls["contracts"][-1] == "Распознанный текст скана"


def test_scan_ocr_failure_reports_file_and_does_not_start_job(web, monkeypatch):
    def fail(data, filename):
        raise OcrError("Распознавание сканов не настроено")

    monkeypatch.setattr("app.web.server.extract_document_text", fail)
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь скан договора"},
        files={"contract": ("scan.png", b"fake-image", "image/png")},
    )
    assert response.status_code == 200
    assert "scan.png" in response.text
    assert "не настроено" in response.text
    assert "/jobs/" not in response.text
    assert web.calls["count"] == 0


def test_unknown_job_returns_404(web):
    assert web.client.get("/jobs/unknown").status_code == 404


def test_panel_tabs_render(web):
    client = web.client
    dialog_id = _create_dialog(client)
    client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Оцени риски по договору"},
    )
    for _ in range(50):
        if any(job.status == "done" for job in web.jobs._jobs.values()):
            break
        time.sleep(0.05)

    for tab, marker in (
        ("sources", "Источники отчёта"),
        ("monitoring", "Мониторинг сессии"),
    ):
        response = client.get(f"/dialogs/{dialog_id}/panel", params={"tab": tab})
        assert response.status_code == 200
        assert marker in response.text

    fallback = client.get(f"/dialogs/{dialog_id}/panel", params={"tab": "unknown"})
    assert "Источники отчёта" in fallback.text


def test_sources_chip_opens_context_panel(web):
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Оцени риски по договору"},
    )
    _wait_job(client, _job_id(response.text), dialog_id, "msg-assistant")

    page = client.get(f"/dialogs/{dialog_id}")
    assert 'data-action="open-context"' in page.text
    assert f"/dialogs/{dialog_id}/panel?tab=sources" in page.text


def test_monitoring_accumulates_and_survives_reopen(web):
    client = web.client
    dialog_id = _create_dialog(client)
    for query in (
        "Оцени риски по договору",
        "Проверь сроки оплаты",
    ):
        response = client.post(
            f"/dialogs/{dialog_id}/analyze",
            data={"query": query},
        )
        _wait_job(client, _job_id(response.text), dialog_id, "msg-assistant")

    panel = client.get(
        f"/dialogs/{dialog_id}/panel", params={"tab": "monitoring"}
    )
    assert "Суммарный расход по диалогу" in panel.text
    assert re.search(r"Запуски</span>\s*<strong>2</strong>", panel.text)
    assert "200" in panel.text
    assert "0.10 ₽" in panel.text
    # В таблице — человекочитаемое название модели и её идентификатор.
    assert "Alice AI LLM Flash" in panel.text
    assert "aliceai-llm-flash" in panel.text
    assert "Тарифы Yandex AI Studio" in panel.text

    # Новый процесс: чаты в памяти пусты, метрики читаются из workspace.
    reopened = TestClient(
        create_app(
            client=None,
            memory=web.memory,
            jobs=JobManager(cache=ResultCache()),
        )
    )
    restored = reopened.get(
        f"/dialogs/{dialog_id}/panel", params={"tab": "monitoring"}
    )
    assert restored.status_code == 200
    assert "Суммарный расход по диалогу" in restored.text
    assert "200" in restored.text
    assert "0.10 ₽" in restored.text


def test_memory_moved_to_settings_modal(web):
    client = web.client
    dialog_id = _create_dialog(client)

    page = client.get(f"/dialogs/{dialog_id}")
    assert "Настройки" in page.text
    assert "Память пользователя" not in page.text

    modal = client.get("/memory")
    assert modal.status_code == 200
    assert "Память и требования" in modal.text
    assert "Сохранить изменения" in modal.text
    assert "Подтверждение" not in modal.text


def test_memory_write_requires_confirmation(web):
    client = web.client
    response = client.post(
        "/memory/request",
        data={"name": "Анна", "requirements": "без предоплаты\nсрок 30 дней"},
    )
    assert response.status_code == 200
    assert "Сохранить память?" in response.text
    assert not web.memory.path.exists()

    action_id = re.search(
        r"/memory/actions/([0-9a-f]+)/reject", response.text
    ).group(1)
    rejected = client.post(f"/memory/actions/{action_id}/reject")
    assert "Изменения отклонены" in rejected.text
    assert not web.memory.path.exists()


def test_memory_approve_persists_profile(web):
    client = web.client
    response = client.post(
        "/memory/request",
        data={"name": "Анна", "requirements": "без предоплаты"},
    )
    action_id = re.search(
        r"/memory/actions/([0-9a-f]+)/approve", response.text
    ).group(1)
    approved = client.post(f"/memory/actions/{action_id}/approve")
    assert "Память обновлена" in approved.text
    assert web.memory.load() == {
        "name": "Анна",
        "contract_requirements": ["без предоплаты"],
    }
    assert "без предоплаты" in approved.text


def test_memory_delete_requires_confirmation(web):
    web.memory.save(
        {"name": "", "contract_requirements": ["первое", "второе"]}
    )
    client = web.client
    request = client.post("/memory/delete-request", data={"index": 0})
    assert "Удалить требование?" in request.text
    assert web.memory.load()["contract_requirements"] == ["первое", "второе"]

    action_id = re.search(
        r"/memory/actions/([0-9a-f]+)/approve", request.text
    ).group(1)
    approved = client.post(f"/memory/actions/{action_id}/approve")
    assert "Требование удалено" in approved.text
    assert web.memory.load()["contract_requirements"] == ["второе"]


def test_memory_delete_out_of_range(web):
    response = web.client.post("/memory/delete-request", data={"index": 5})
    assert "Требование не найдено" in response.text


def test_unknown_confirmation_action_is_reported(web):
    response = web.client.post("/memory/actions/unknown/approve")
    assert "Запрос уже неактуален" in response.text


def test_dialog_page_restores_saved_report(web):
    client = web.client
    dialog_id = _create_dialog(client)
    workspace_module.Workspace(dialog_id).write("report", REPORT)

    page = client.get(f"/dialogs/{dialog_id}")
    assert "Срок оплаты завышен" in page.text
    assert "ГК РФ" in page.text


def test_dialog_page_restores_query_from_old_report(web):
    client = web.client
    dialog_id = _create_dialog(client)
    workspace_module.Workspace(dialog_id).write(
        "report",
        "# Отчёт о рисках\n\n"
        "Запрос: проверь договор поставки\n\n"
        "## Краткое резюме\n\n"
        "Есть риск просрочки.\n",
    )

    fresh = TestClient(create_app(client=None, memory=web.memory, jobs=web.jobs))
    page = fresh.get(f"/dialogs/{dialog_id}")

    assert 'class="msg msg-user"' in page.text
    assert "проверь договор поставки" in page.text
    assert "Есть риск просрочки." in page.text


def test_chat_history_survives_restart(web, monkeypatch):
    monkeypatch.setattr(
        "app.web.server.extract_document_text",
        lambda data, filename: DocumentText(text="Текст договора"),
    )
    client = web.client
    dialog_id = _create_dialog(client)
    response = client.post(
        f"/dialogs/{dialog_id}/analyze",
        data={"query": "Проверь договор поставки"},
        files=[("contract", ("dogovor.pdf", b"data", "application/pdf"))],
    )
    _wait_job(client, _job_id(response.text), dialog_id, "msg-assistant")

    history = web.root / dialog_id / "messages.json"
    assert history.exists()

    fresh = TestClient(create_app(client=None, memory=web.memory, jobs=web.jobs))
    page = fresh.get(f"/dialogs/{dialog_id}")

    assert 'class="msg msg-user"' in page.text
    assert "Проверь договор поставки" in page.text
    assert "Срок оплаты завышен" in page.text


def test_rename_dialog_updates_title(web):
    client = web.client
    dialog_id = _create_dialog(client)

    form = client.get(f"/dialogs/{dialog_id}/rename")
    assert form.status_code == 200
    assert "Переименовать чат" in form.text

    renamed = client.post(
        f"/dialogs/{dialog_id}/rename",
        data={"title": "  Договор поставки № 42  "},
    )
    assert renamed.status_code == 204
    assert renamed.headers["hx-redirect"] == f"/dialogs/{dialog_id}"

    page = client.get(f"/dialogs/{dialog_id}")
    assert "Договор поставки № 42" in page.text

    empty = client.post(
        f"/dialogs/{dialog_id}/rename", data={"title": "   "}
    )
    assert empty.status_code == 200
    assert "Название не может быть пустым" in empty.text


def test_delete_dialog_requires_confirmation(web):
    client = web.client
    dialog_id = _create_dialog(client)
    path = workspace_module.Workspace(dialog_id)
    path.write("report", REPORT)

    request = client.get(f"/dialogs/{dialog_id}/delete-request")
    assert request.status_code == 200
    assert "Удалить диалог?" in request.text
    assert "нельзя отменить" in request.text
    assert path.path.exists()

    action_id = re.search(
        r"/dialogs/actions/([0-9a-f]+)/approve", request.text
    ).group(1)
    approved = client.post(f"/dialogs/actions/{action_id}/approve")
    assert approved.status_code == 204
    assert approved.headers["hx-redirect"] == "/"
    assert not path.path.exists()


def test_delete_dialog_can_be_rejected(web):
    client = web.client
    dialog_id = _create_dialog(client)
    workspace = workspace_module.Workspace(dialog_id)
    workspace.write("report", REPORT)

    request = client.get(f"/dialogs/{dialog_id}/delete-request")
    action_id = re.search(
        r"/dialogs/actions/([0-9a-f]+)/reject", request.text
    ).group(1)
    rejected = client.post(f"/dialogs/actions/{action_id}/reject")
    assert rejected.status_code == 200
    assert "Удаление отменено" in rejected.text
    assert workspace.path.exists()


def test_parse_sources_deduplicates_and_splits():
    sources = parse_sources(REPORT)
    assert len(sources) == 1
    assert sources[0]["title"] == "ГК РФ"
    assert sources[0]["detail"] == "статья 309, страница 12"


def test_dialogue_report_hides_service_sections():
    report = (
        "# Итоговый отчёт\n\n"
        "Запрос: проверь договор\n\n"
        "## Краткое резюме\n\n"
        "Есть два риска.\n\n"
        "## Проверка цитат\n\n"
        "Цитаты в порядке.\n\n"
        "## Источники\n\n"
        "- Источник: ГК РФ, статья 309\n"
    )
    result = dialogue_report(report)
    assert "Запрос:" not in result
    assert "Проверка цитат" not in result
    assert "Источники" not in result
    assert "# Итоговый отчёт" not in result
    assert "Есть два риска." in result


def test_render_markdown_escapes_model_html():
    rendered = str(render_markdown("<script>alert(1)</script>\n\n**ok**"))
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<strong>ok</strong>" in rendered


def test_render_markdown_blocks_dangerous_links():
    rendered = str(
        render_markdown(
            "[x](javascript:alert(1))\n\n"
            "![i](data:text/html;base64,PHNjcmlwdD4=)\n\n"
            "[ok](https://example.com/docs)"
        )
    )
    assert "javascript:" not in rendered
    assert "data:text/html" not in rendered
    assert 'href="#"' in rendered
    assert 'src="#"' in rendered
    assert 'href="https://example.com/docs"' in rendered
