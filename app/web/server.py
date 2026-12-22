"""FastAPI-приложение DocsAnalyzer: чат, диалоги, источники, подтверждения.

Веб-слой — отдельный клиент к ``app.main.run_pipeline``. Логика агентов,
мониторинга и бюджета не меняется: здесь только HTTP-маршруты, фоновые
задачи и HTML-шаблоны.
"""

from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import MAX_CONTRACT_FILES, build_client
from app.confirm import ConfirmationGate
from app.extract import extract_document_text
from app.intake import check_request
from app.memory import MemoryError, UserMemory, _validate as validate_profile
from app.monitoring import EventLogger, PRICING_DATE, SessionMonitor
from app.ocr import OcrError
from app.pdf import PdfError
from app.web.jobs import Job, JobManager
from app.web.result_cache import ResultCache
from app.web.utils import (
    aggregate_message_metrics,
    asset_version,
    combine_contract_text,
    contract_limit_warning,
    dialog_date_group,
    dialog_ids,
    dialog_mtime,
    dialog_updated_at,
    error_message,
    format_time,
    intake_message,
    load_messages,
    load_monitoring,
    message_from_result,
    messages_from_report,
    model_rows,
    new_dialog_id,
    progress_steps,
    query_from_report,
    read_dialog_title,
    record_monitoring,
    render_markdown,
    save_dialog_title,
    save_messages,
    status_label,
)
from app.workspace import DOC_REPORT, Workspace

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(BASE_DIR / "templates"))
TEMPLATES.env.filters["markdown"] = render_markdown
TEMPLATES.env.filters["status_label"] = status_label
TEMPLATES.env.filters["humantime"] = format_time
TEMPLATES.env.globals["asset_version"] = asset_version


def _intspace(value) -> str:
    try:
        return f"{int(value):,}".replace(",", "\u202f")
    except (TypeError, ValueError):
        return "0"


def _money(value) -> str:
    try:
        return f"{float(value):.2f} ₽"
    except (TypeError, ValueError):
        return "0.00 ₽"


TEMPLATES.env.filters["intspace"] = _intspace
TEMPLATES.env.filters["money"] = _money

_UNSET = object()
_ANALYSIS_DOCUMENTS = ("plan", "legal", "finance", "report", "safety")


def _workspace(dialog_id: str) -> Workspace:
    try:
        return Workspace(dialog_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Диалог не найден") from exc


def _empty_profile() -> dict:
    return {"name": "", "contract_requirements": []}


def create_app(
    *,
    client=_UNSET,
    client_error: str | None = None,
    memory: UserMemory | None = None,
    jobs: JobManager | None = None,
    pipeline_kwargs: dict | None = None,
):
    """Создаёт приложение; зависимости можно подменить в тестах."""
    if client is _UNSET:
        try:
            client = build_client()
        except RuntimeError as exc:
            client = None
            if client_error is None:
                client_error = str(exc)
    memory = memory or UserMemory()
    result_cache = ResultCache()
    if jobs is None:
        jobs = JobManager(cache=result_cache)
    elif getattr(jobs, "cache", None) is not None:
        result_cache = jobs.cache
    pipeline_kwargs = dict(pipeline_kwargs or {})
    gate = ConfirmationGate(
        SessionMonitor(session_id="web-memory", logger=EventLogger())
    )
    intake_logger = EventLogger()

    chats: dict[str, list[dict]] = {}
    contract_cache: dict[str, dict] = {}
    chat_lock = threading.Lock()

    app = FastAPI(title="DocsAnalyzer", docs_url=None, redoc_url=None)
    app.mount(
        "/static",
        StaticFiles(directory=str(BASE_DIR / "static")),
        name="static",
    )

    def profile() -> tuple[dict, str | None]:
        try:
            return memory.load(), None
        except (MemoryError, ValueError) as exc:
            return _empty_profile(), str(exc)

    def _require_dialog(dialog_id: str):
        workspace = _workspace(dialog_id)
        with chat_lock:
            known = dialog_id in chats
        if not workspace.path.exists() and not known:
            raise HTTPException(status_code=404, detail="Диалог не найден")
        return workspace

    def _short(text: str, limit: int = 54) -> str:
        text = " ".join((text or "").split())
        return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

    def dialog_title(dialog_id: str) -> str:
        custom = read_dialog_title(dialog_id)
        if custom:
            return custom
        with chat_lock:
            cached = list(chats.get(dialog_id, []))
        first_user = next(
            (item for item in cached if item["role"] == "user"), None
        )
        if first_user:
            return _short(first_user.get("content") or "")
        report = _workspace(dialog_id).read(DOC_REPORT)
        if report:
            query = query_from_report(report)
            if query:
                return _short(query)
            return "Отчёт по договору"
        return "Новый диалог"

    def dialogs() -> list[dict]:
        current = dialog_ids()
        with chat_lock:
            extra = [d for d in chats if d not in current]
        items = [
            {
                "id": name,
                "title": dialog_title(name),
                "mtime": dialog_mtime(name),
                "updated_at": dialog_updated_at(name),
                "draft": False,
            }
            for name in current
        ] + [
            {
                "id": name,
                "title": dialog_title(name),
                "mtime": "",
                "updated_at": dialog_updated_at(name),
                "draft": True,
            }
            for name in extra
        ]
        items.sort(key=lambda item: item["updated_at"], reverse=True)
        for item in items:
            item["group"] = dialog_date_group(item["updated_at"])
        return items

    def dialog_groups() -> list[dict]:
        groups: list[dict] = []
        for item in dialogs():
            if not groups or groups[-1]["label"] != item["group"]:
                groups.append({"label": item["group"], "dialogs": []})
            groups[-1]["dialogs"].append(item)
        return groups

    def messages_for(dialog_id: str) -> list[dict]:
        with chat_lock:
            cached = list(chats.get(dialog_id, []))
        if cached:
            return cached
        restored = load_messages(dialog_id)
        if not restored:
            report = _workspace(dialog_id).read(DOC_REPORT)
            if report:
                restored = messages_from_report(report)
        if restored:
            with chat_lock:
                existing = chats.get(dialog_id)
                if existing:
                    restored = list(existing)
                else:
                    chats[dialog_id] = restored
        return restored

    def last_assistant(messages: list[dict]) -> dict | None:
        return next(
            (item for item in reversed(messages) if item["role"] == "assistant"),
            None,
        )

    def context(dialog_id: str, tab: str = "sources") -> dict:
        messages = messages_for(dialog_id)
        last = last_assistant(messages) or {}
        metrics = load_monitoring(dialog_id) or aggregate_message_metrics(
            messages
        )
        return {
            "dialog_id": dialog_id,
            "tab": tab,
            "sources": last.get("sources", []),
            "metrics": metrics,
            "model_rows": model_rows(metrics),
            "pricing_date": PRICING_DATE,
        }

    def add_message(dialog_id: str, message: dict) -> None:
        with chat_lock:
            bucket = chats.setdefault(dialog_id, [])
            bucket.append(message)
            # Пишем под тем же замком: иначе параллельное добавление ответа
            # могло бы перезаписать файл более старым снимком истории.
            try:
                save_messages(dialog_id, bucket)
            except (OSError, TypeError, ValueError):
                # История в памяти остаётся рабочей; сбой записи не должен
                # ломать текущий чат.
                pass

    def page_context(dialog_id: str, tab: str = "sources") -> dict:
        messages = messages_for(dialog_id)
        title = dialog_title(dialog_id)
        active_job = jobs.active_job_for(dialog_id)
        return {
            "dialog_id": dialog_id,
            "title": title,
            "dialog_groups": dialog_groups(),
            "messages": messages,
            "client_error": client_error,
            **context(dialog_id, tab),
            "job": active_job,
            "steps": progress_steps(active_job) if active_job else [],
            "max_attachments": MAX_CONTRACT_FILES,
        }

    def reset_failed_run(dialog_id: str, job: Job) -> None:
        """Сбрасывает состояние неудачного запуска, чтобы диалог не «залипал».

        Заблокированный договор нельзя оставлять в ``contract_cache``: иначе
        следующий вопрос без нового файла снова анализирует его же и снова
        получает блокировку. Старые report/plan/agent-файлы тоже удаляем:
        они относятся к другому запуску и вводят пользователя в заблуждение.
        История переписки, мониторинг и название диалога сохраняются.
        """
        blocked_contract = job.result is not None and any(
            verdict.get("source") == "contract"
            and verdict.get("verdict") != "safe"
            for verdict in (job.result.safety or [])
        )
        if blocked_contract:
            with chat_lock:
                contract_cache.pop(dialog_id, None)
        result_cache.drop_dialog(dialog_id)
        workspace = _workspace(dialog_id)
        for name in _ANALYSIS_DOCUMENTS:
            workspace.remove(name)

    def make_on_complete(dialog_id: str):
        def on_complete(job: Job) -> None:
            failed = job.error is not None or (
                job.result is not None and job.result.status == "blocked"
            )
            if failed:
                reset_failed_run(dialog_id, job)
            if job.result is not None:
                for note in job.extraction_notes:
                    if note and note not in job.result.notes:
                        job.result.notes.append(note)
                message = message_from_result(job.result)
                add_message(dialog_id, message)
                record_monitoring(dialog_id, message.get("metrics") or {})
            elif job.error:
                add_message(dialog_id, error_message(job.error))

        return on_complete

    @app.get("/")
    def index():
        with chat_lock:
            known = set(chats) | set(dialog_ids())
            dialog_id = new_dialog_id(known)
        return RedirectResponse(f"/dialogs/{dialog_id}", status_code=303)

    @app.get("/healthz")
    def healthz():
        return JSONResponse({"status": "ok", "client": client is not None})

    @app.post("/dialogs")
    def create_dialog():
        with chat_lock:
            known = set(chats) | set(dialog_ids())
            dialog_id = new_dialog_id(known)
            chats[dialog_id] = []
        return RedirectResponse(f"/dialogs/{dialog_id}", status_code=303)

    @app.get("/dialogs/{dialog_id}", response_class=HTMLResponse)
    def dialog_page(request: Request, dialog_id: str):
        _workspace(dialog_id)
        return TEMPLATES.TemplateResponse(
            request, "dialog.html", page_context(dialog_id)
        )

    @app.get("/dialogs/{dialog_id}/rename", response_class=HTMLResponse)
    def rename_form(request: Request, dialog_id: str):
        _require_dialog(dialog_id)
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_rename_dialog.html",
            {
                "dialog_id": dialog_id,
                "title": dialog_title(dialog_id),
                "error": None,
            },
        )

    @app.post("/dialogs/{dialog_id}/rename", response_class=HTMLResponse)
    def rename_dialog(request: Request, dialog_id: str, title: str = Form("")):
        _require_dialog(dialog_id)
        try:
            save_dialog_title(dialog_id, title)
        except ValueError as exc:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_rename_dialog.html",
                {
                    "dialog_id": dialog_id,
                    "title": title,
                    "error": str(exc),
                },
            )
        return Response(
            status_code=204,
            headers={"HX-Redirect": f"/dialogs/{dialog_id}"},
        )

    @app.get("/dialogs/{dialog_id}/delete-request", response_class=HTMLResponse)
    def delete_request(request: Request, dialog_id: str):
        _require_dialog(dialog_id)
        if jobs.active_for(dialog_id):
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_close_and_toast.html",
                {
                    "text": "Дождитесь завершения анализа, затем удалите диалог.",
                    "kind": "error",
                },
            )
        action = gate.request(
            "dialog_delete",
            {"dialog_id": dialog_id, "title": dialog_title(dialog_id)},
        )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_confirm.html",
            {
                "action": action,
                "action_base": "/dialogs/actions",
                "title": "Удалить диалог?",
                "description": (
                    "Диалог и его рабочая область будут удалены. "
                    "Это действие нельзя отменить."
                ),
                "summary": (
                    f"{dialog_title(dialog_id)}\n{dialog_id}\n"
                    f"Будут удалены файлы workspace/{dialog_id}."
                ),
                "confirm_label": "Удалить",
                "danger": True,
            },
        )

    @app.post(
        "/dialogs/actions/{action_id}/approve", response_class=HTMLResponse
    )
    def dialog_delete_approve(request: Request, action_id: str):
        try:
            action = gate.approve(action_id)
        except KeyError:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_close_and_toast.html",
                {"text": "Запрос уже неактуален.", "kind": "error"},
            )
        if action.kind != "dialog_delete":
            raise HTTPException(status_code=400, detail="Неверный тип действия")
        dialog_id = action.payload["dialog_id"]
        if jobs.active_for(dialog_id):
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_close_and_toast.html",
                {
                    "text": "Анализ ещё идёт, удаление отменено.",
                    "kind": "error",
                },
            )
        workspace = _workspace(dialog_id)
        if workspace.path.exists():
            shutil.rmtree(workspace.path)
        with chat_lock:
            chats.pop(dialog_id, None)
            contract_cache.pop(dialog_id, None)
        result_cache.drop_dialog(dialog_id)
        return Response(status_code=204, headers={"HX-Redirect": "/"})

    @app.post(
        "/dialogs/actions/{action_id}/reject", response_class=HTMLResponse
    )
    def dialog_delete_reject(request: Request, action_id: str):
        try:
            gate.reject(action_id, reason="пользователь отклонил")
        except KeyError:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_close_and_toast.html",
                {"text": "Запрос уже неактуален.", "kind": "error"},
            )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_close_and_toast.html",
            {"text": "Удаление отменено, диалог сохранён.", "kind": "warn"},
        )

    @app.post("/dialogs/{dialog_id}/analyze", response_class=HTMLResponse)
    async def analyze(
        request: Request,
        dialog_id: str,
        query: str = Form(""),
        contract: list[UploadFile] | None = File(None),
    ):
        _workspace(dialog_id)
        query = (query or "").strip()
        if not query:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_toast_oob.html",
                {
                    "text": "Опишите, что нужно проверить в договоре.",
                    "kind": "error",
                },
            )

        uploads = [item for item in (contract or []) if item.filename]
        attachment_names = [item.filename for item in uploads]

        if len(uploads) > MAX_CONTRACT_FILES:
            user_message = {
                "role": "user",
                "content": query,
                "created_at": "",
                "attachments": attachment_names,
            }
            add_message(dialog_id, user_message)
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_new_exchange.html",
                {
                    "dialog_id": dialog_id,
                    "user_message": user_message,
                    "error_message": error_message(
                        f"Можно прикрепить не более {MAX_CONTRACT_FILES} PDF "
                        f"за один раз, выбрано {len(uploads)}."
                    ),
                    "job": None,
                },
            )

        documents: list[tuple[str, str]] = []
        scan_notes: list[str] = []
        for upload in uploads:
            data = await upload.read()
            try:
                extracted = await asyncio.to_thread(
                    extract_document_text, data, upload.filename
                )
            except (PdfError, OcrError) as exc:
                intake_logger.log(
                    "document_extract_error",
                    dialog_id=dialog_id,
                    suffix=Path(upload.filename or "").suffix.lower(),
                    error=type(exc).__name__,
                    message=str(exc)[:300],
                )
                user_message = {
                    "role": "user",
                    "content": query,
                    "created_at": "",
                    "attachments": attachment_names,
                }
                add_message(dialog_id, user_message)
                return TEMPLATES.TemplateResponse(
                    request,
                    "partials/_new_exchange.html",
                    {
                        "dialog_id": dialog_id,
                        "user_message": user_message,
                        "error_message": error_message(
                            f"Файл «{upload.filename}»: {exc}"
                        ),
                        "job": None,
                    },
                )
            documents.append((upload.filename, extracted.text))
            if extracted.ocr_used:
                intake_logger.log(
                    "document_ocr",
                    dialog_id=dialog_id,
                    ocr_pages=extracted.ocr_pages,
                    pages_total=extracted.pages_total,
                    truncated=extracted.truncated,
                    chars=len(extracted.text),
                )
                if extracted.note:
                    scan_notes.append(extracted.note)

        contract_text = combine_contract_text(documents)
        if documents:
            with chat_lock:
                contract_cache[dialog_id] = {
                    "text": contract_text,
                    "names": attachment_names,
                }

        with chat_lock:
            cached_contract = contract_cache.get(dialog_id)
        effective_contract = contract_text or (
            cached_contract.get("text") if cached_contract else ""
        )
        effective_names = attachment_names or (
            cached_contract.get("names", []) if cached_contract else []
        )
        warning_message = contract_limit_warning(effective_contract)

        decision = check_request(
            query, has_contract=bool(effective_contract)
        )
        intake_logger.log(
            "intake_decision",
            action=decision.action,
            kind=decision.kind,
            reason=decision.reason,
            matched=decision.matched,
            query_chars=len(query),
            has_contract=bool(effective_contract),
            dialog_id=dialog_id,
        )

        user_message = {
            "role": "user",
            "content": query,
            "created_at": "",
            "attachments": attachment_names,
        }
        add_message(dialog_id, user_message)

        if not decision.allowed:
            reply = intake_message(decision)
            add_message(dialog_id, reply)
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_new_exchange.html",
                {
                    "dialog_id": dialog_id,
                    "user_message": user_message,
                    "error_message": None,
                    "intake_message": reply,
                    "job": None,
                },
            )

        memory_for_cache = pipeline_kwargs.get("memory", memory)
        try:
            cache_profile = memory_for_cache.load()
        except (MemoryError, ValueError):
            cache_profile = profile()[0]
        job = jobs.start(
            dialog_id,
            query,
            effective_contract,
            contract_names=effective_names,
            extraction_notes=scan_notes,
            on_complete=make_on_complete(dialog_id),
            client=client,
            cache_key=ResultCache.key(
                dialog_id,
                query,
                effective_contract,
                cache_profile,
            ),
            **pipeline_kwargs,
        )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_new_exchange.html",
            {
                "dialog_id": dialog_id,
                "user_message": user_message,
                "error_message": None,
                "intake_message": None,
                "job": job,
                "steps": progress_steps(job),
                "warning_message": warning_message,
                "scan_notes": scan_notes,
            },
        )

    @app.get("/jobs/{job_id}", response_class=HTMLResponse)
    def job_status(request: Request, job_id: str, dialog_id: str = ""):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Задача не найдена")
        dialog_id = dialog_id or job.dialog_id
        if job.status in {"queued", "running"}:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/_job_status.html",
                {
                    "job": job,
                    "dialog_id": dialog_id,
                    "steps": progress_steps(job),
                },
            )
        if job.status == "error":
            message = error_message(job.error or "Неизвестная ошибка")
        else:
            message = (
                message_from_result(job.result)
                if job.result is not None
                else error_message("Пайплайн завершился без результата")
            )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_job_done.html",
            {"m": message, "dialog_id": dialog_id, **context(dialog_id)},
        )

    @app.get("/dialogs/{dialog_id}/panel", response_class=HTMLResponse)
    def panel(request: Request, dialog_id: str, tab: str = "sources"):
        _workspace(dialog_id)
        if tab not in {"sources", "monitoring"}:
            tab = "sources"
        return TEMPLATES.TemplateResponse(
            request, "partials/_context.html", context(dialog_id, tab)
        )

    def settings_response(
        request: Request,
        *,
        text: str | None = None,
        kind: str = "ok",
    ):
        profile_data, memory_error = profile()
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_settings_modal.html",
            {
                "profile": profile_data,
                "memory_error": memory_error,
                "toast": text,
                "toast_kind": kind,
            },
        )

    @app.get("/memory", response_class=HTMLResponse)
    def memory_modal(request: Request):
        return settings_response(request)

    @app.post("/memory/request", response_class=HTMLResponse)
    def memory_request(
        request: Request,
        name: str = Form(""),
        requirements: str = Form(""),
    ):
        candidate = {
            "name": name,
            "contract_requirements": [
                line.strip()
                for line in (requirements or "").splitlines()
                if line.strip()
            ],
        }
        try:
            candidate = validate_profile(candidate)
        except MemoryError as exc:
            return settings_response(request, text=str(exc), kind="error")
        action = gate.request("memory_write", {"profile": candidate})
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_confirm.html",
            {
                "action": action,
                "title": "Сохранить память?",
                "description": (
                    "Профиль будет записан в memory/user.json и попадёт "
                    "в следующие диалоги."
                ),
                "summary": _profile_summary(candidate),
            },
        )

    @app.post("/memory/delete-request", response_class=HTMLResponse)
    def memory_delete_request(request: Request, index: int = Form(...)):
        profile_data, _ = profile()
        requirements = profile_data.get("contract_requirements") or []
        if type(index) is not int or not 0 <= index < len(requirements):
            return settings_response(
                request, text="Требование не найдено.", kind="error"
            )
        action = gate.request(
            "memory_delete",
            {"index": index, "text": requirements[index]},
        )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/_confirm.html",
            {
                "action": action,
                "title": "Удалить требование?",
                "description": "Требование будет удалено из памяти после подтверждения.",
                "summary": requirements[index],
            },
        )

    @app.post("/memory/actions/{action_id}/approve", response_class=HTMLResponse)
    def memory_approve(request: Request, action_id: str):
        try:
            action = gate.approve(action_id)
        except KeyError:
            return settings_response(
                request, text="Запрос уже неактуален.", kind="error"
            )
        try:
            if action.kind == "memory_write":
                memory.save(action.payload["profile"])
                text = "Память обновлена."
            elif action.kind == "memory_delete":
                memory.remove_requirement(action.payload["index"])
                text = "Требование удалено."
            else:
                text = "Действие выполнено."
            return settings_response(request, text=text)
        except MemoryError as exc:
            return settings_response(request, text=str(exc), kind="error")

    @app.post("/memory/actions/{action_id}/reject", response_class=HTMLResponse)
    def memory_reject(request: Request, action_id: str):
        try:
            gate.reject(action_id, reason="пользователь отклонил")
        except KeyError:
            return settings_response(
                request, text="Запрос уже неактуален.", kind="error"
            )
        return settings_response(
            request, text="Изменения отклонены, память не тронута.", kind="warn"
        )

    return app


def _profile_summary(profile: dict) -> str:
    name = profile.get("name") or "—"
    requirements = profile.get("contract_requirements") or []
    if not requirements:
        return f"Имя: {name}\nТребования: не заданы"
    lines = [f"Имя: {name}", "Требования:"]
    lines.extend(f"• {item}" for item in requirements)
    return "\n".join(lines)


app = create_app()
