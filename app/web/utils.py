"""Вспомогательные функции веб-слоя: диалоги, источники, markdown, прогресс."""

from __future__ import annotations

import html
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

import markdown
from markupsafe import Markup

from app.config import MAX_CONTRACT_CHARS
from app.monitoring import model_label
from app.workspace import WORKSPACE_ROOT

SOURCE_RE = re.compile(r"Источник:\s*(.+)")
_MD_URL_RE = re.compile(r'(?P<attr>href|src)="(?P<url>[^"]*)"', re.IGNORECASE)
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_SAFE_URL_SCHEMES = ("http://", "https://", "mailto:")
_URL_WHITESPACE_RE = re.compile(r"[\x00-\x20]+")

STATUS_LABELS = {
    "ok": "Готово",
    "partial": "Есть замечания",
    "blocked": "Заблокировано",
    "declined": "Ответ",
    "error": "Ошибка",
    "idle": "Ожидание",
    "running": "В работе",
}

TITLE_FILE = "title.txt"
MAX_TITLE_LENGTH = 120

AGENT_LABELS = {
    "legal": "Юридический анализ",
    "finance": "Финансовый анализ",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def contract_limit_warning(text: str) -> str | None:
    """Предупреждение, если договор длиннее лимита, который видят агенты."""
    if len(text) <= MAX_CONTRACT_CHARS:
        return None
    limit = f"{MAX_CONTRACT_CHARS:,}".replace(",", " ")
    total = f"{len(text):,}".replace(",", " ")
    return (
        f"Текст договора — {total} символов, лимит — {limit}. "
        f"Агенты проанализируют только первые {limit} символов; "
        "условия ближе к концу документа останутся без проверки."
    )


def combine_contract_text(documents: list[tuple[str, str]]) -> str:
    """Склеивает несколько PDF в один текст с заголовками по именам файлов.

    Для одного документа текст возвращается без изменений: так сохраняется
    прежнее поведение и кэш повторных запросов. Имена файлов — недоверенные
    данные, поэтому переносы строк и лишние пробелы в них схлопываются.
    """
    cleaned: list[tuple[str, str]] = []
    for name, text in documents:
        safe_name = " ".join((name or "").split())[:160] or "без имени"
        cleaned.append((safe_name, text))
    if len(cleaned) == 1:
        return cleaned[0][1]
    parts = [
        f"=== Документ: {name} ===\n{text.strip()}"
        for name, text in cleaned
    ]
    return "\n\n".join(parts)


def format_time(value: str | None) -> str:
    """Короткое локальное время сообщения вместо сырого ISO-таймстемпа."""
    if not value:
        return ""
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return str(value)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    local = moment.astimezone()
    now = datetime.now(local.tzinfo)
    if local.date() == now.date():
        return local.strftime("%H:%M")
    if local.year == now.year:
        return local.strftime("%d.%m, %H:%M")
    return local.strftime("%d.%m.%Y %H:%M")


def status_label(status: str | None) -> str:
    return STATUS_LABELS.get(status or "idle", status or "Ожидание")


STATIC_DIR = Path(__file__).resolve().parent / "static"


def asset_version() -> str:
    """Метка версии CSS/JS, чтобы браузер не показывал устаревшие файлы."""
    latest = 0.0
    for name in ("css/app.css", "js/app.js"):
        try:
            latest = max(latest, (STATIC_DIR / name).stat().st_mtime)
        except OSError:
            continue
    return str(int(latest))


def dialog_ids() -> list[str]:
    """Существующие диалоги: workspace с отчётом, планом или историей.

    ``messages.json`` важен для диалогов, где анализ был заблокирован
    safety-агентом: отчёта и плана там нет, но история переписки должна
    оставаться доступной после перезапуска.
    """
    if not WORKSPACE_ROOT.exists():
        return []
    items = []
    for path in WORKSPACE_ROOT.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        if not (
            (path / "report.md").exists()
            or (path / "plan.md").exists()
            or (path / MESSAGES_FILE).exists()
        ):
            continue
        items.append(path)
    items.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [path.name for path in items]


def dialog_mtime(dialog_id: str) -> str:
    """Короткая метка времени диалога для списка слева."""
    moment = dialog_updated_at(dialog_id)
    now = datetime.now()
    if moment.date() == now.date():
        return moment.strftime("%H:%M")
    if moment.year == now.year:
        return moment.strftime("%d.%m")
    return moment.strftime("%d.%m.%Y")


_RU_MONTHS = (
    "Январь",
    "Февраль",
    "Март",
    "Апрель",
    "Май",
    "Июнь",
    "Июль",
    "Август",
    "Сентябрь",
    "Октябрь",
    "Ноябрь",
    "Декабрь",
)


def dialog_updated_at(dialog_id: str) -> datetime:
    """Локальное время последней активности в каталоге диалога."""
    path = WORKSPACE_ROOT / dialog_id
    try:
        stamps = [path.stat().st_mtime]
        stamps.extend(
            child.stat().st_mtime
            for child in path.iterdir()
            if child.is_file()
        )
        return datetime.fromtimestamp(max(stamps))
    except OSError:
        return datetime.now()


def dialog_date_group(
    moment: datetime | None = None,
    now: datetime | None = None,
) -> str:
    """Группа диалога для списка: сегодня, вчера, неделя, месяц."""
    moment = moment or datetime.now()
    current = now or datetime.now()
    if moment.tzinfo is not None:
        moment = moment.astimezone().replace(tzinfo=None)
    if current.tzinfo is not None:
        current = current.astimezone().replace(tzinfo=None)
    days = (current.date() - moment.date()).days
    if days <= 0:
        return "Сегодня"
    if days == 1:
        return "Вчера"
    if days < 7:
        return "Предыдущие 7 дней"
    if days < 30:
        return "Предыдущие 30 дней"
    return f"{_RU_MONTHS[moment.month - 1]} {moment.year}"


def read_dialog_title(dialog_id: str) -> str:
    """Пользовательское название диалога из workspace/<id>/title.txt."""
    path = WORKSPACE_ROOT / dialog_id / TITLE_FILE
    try:
        title = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    return " ".join(title.split())[:MAX_TITLE_LENGTH]


def save_dialog_title(dialog_id: str, title: str) -> str:
    """Сохраняет название рядом с рабочей областью диалога."""
    clean = " ".join((title or "").split())
    if not clean:
        raise ValueError("Название не может быть пустым")
    if len(clean) > MAX_TITLE_LENGTH:
        raise ValueError(f"Название длиннее {MAX_TITLE_LENGTH} символов")
    path = WORKSPACE_ROOT / dialog_id
    path.mkdir(parents=True, exist_ok=True)
    (path / TITLE_FILE).write_text(clean, encoding="utf-8")
    return clean


def new_dialog_id(existing: set[str] | None = None) -> str:
    """Уникальный идентификатор вида dialog-20261208-143015."""
    existing = set(existing or ())
    base = datetime.now().strftime("dialog-%Y%m%d-%H%M%S")
    candidate = base
    suffix = 2
    while candidate in existing:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


MESSAGES_FILE = "messages.json"
MONITORING_FILE = "monitoring.json"
MONITORING_MAX_RUNS = 200
_MONITORING_LOCK = threading.Lock()
_METRIC_SUM_KEYS = (
    "elapsed_seconds",
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "total_tokens",
    "cost_rub",
    "unknown_usage_calls",
    "errors",
    "saved_cost_rub",
    "saved_tokens",
)
_MODEL_SUM_KEYS = (
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "cost_rub",
    "unknown_usage_calls",
    "errors",
)


def merge_metrics(items) -> dict:
    """Суммирует метрики нескольких запусков в одну сводку по диалогу."""
    runs = [
        item
        for item in (items or [])
        if isinstance(item, dict) and item
    ]
    if not runs:
        return {}
    merged: dict = {key: 0 for key in _METRIC_SUM_KEYS}
    merged["runs"] = len(runs)
    merged["cache_hits"] = 0
    by_model: dict[str, dict] = {}
    for metrics in runs:
        for key in _METRIC_SUM_KEYS:
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                merged[key] += value
        if metrics.get("cache_hit"):
            merged["cache_hits"] += 1
        for name, info in (metrics.get("by_model") or {}).items():
            if not isinstance(info, dict):
                continue
            bucket = by_model.setdefault(
                str(name),
                {key: 0 for key in _MODEL_SUM_KEYS},
            )
            for key in _MODEL_SUM_KEYS:
                value = info.get(key)
                if isinstance(value, (int, float)) and not isinstance(
                    value, bool
                ):
                    bucket[key] += value
    for bucket in by_model.values():
        bucket["cost_rub"] = round(bucket["cost_rub"], 4)
    merged["by_model"] = by_model
    merged["elapsed_seconds"] = round(merged["elapsed_seconds"], 1)
    merged["cost_rub"] = round(merged["cost_rub"], 4)
    return merged


def aggregate_message_metrics(messages) -> dict:
    """Сводка по метрикам всех ответов ассистента в диалоге."""
    return merge_metrics(
        [
            message.get("metrics")
            for message in (messages or [])
            if message.get("role") == "assistant" and message.get("metrics")
        ]
    )


def _monitoring_path(dialog_id: str) -> Path:
    return WORKSPACE_ROOT / dialog_id / MONITORING_FILE


def load_monitoring_runs(dialog_id: str) -> list[dict]:
    """Читает сохранённые метрики запусков диалога."""
    path = _monitoring_path(dialog_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    runs = data.get("runs") if isinstance(data, dict) else data
    if not isinstance(runs, list):
        return []
    return [run for run in runs if isinstance(run, dict) and run]


def load_monitoring(dialog_id: str) -> dict:
    """Суммарные метрики всех сохранённых запусков диалога."""
    return merge_metrics(load_monitoring_runs(dialog_id))


def record_monitoring(dialog_id: str, metrics: dict | None) -> dict:
    """Дописывает метрики запуска в workspace и возвращает новую сводку."""
    if not isinstance(metrics, dict) or not metrics:
        return load_monitoring(dialog_id)
    path = _monitoring_path(dialog_id)
    with _MONITORING_LOCK:
        runs = load_monitoring_runs(dialog_id)
        runs.append(dict(metrics))
        runs = runs[-MONITORING_MAX_RUNS:]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".tmp")
            temp.write_text(
                json.dumps({"runs": runs}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp.replace(path)
        except (OSError, TypeError, ValueError):
            pass
    return merge_metrics(runs)


def _messages_path(dialog_id: str) -> Path:
    return WORKSPACE_ROOT / dialog_id / MESSAGES_FILE


def load_messages(dialog_id: str) -> list[dict]:
    """Читает сохранённую историю реплик диалога.

    История лежит в workspace рядом с отчётом и мониторингом: перезапуск
    процесса не должен оставлять в чате только ответ агента без запроса.
    """
    path = _messages_path(dialog_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("messages") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}
    ]


def save_messages(dialog_id: str, messages) -> None:
    """Атомарно сохраняет историю реплик диалога в workspace."""
    path = _messages_path(dialog_id)
    payload = {
        "messages": [
            dict(item) for item in (messages or []) if isinstance(item, dict)
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    temp.replace(path)


_QUERY_RE = re.compile(r"^Запрос:\s*(.+)$", re.MULTILINE)


def query_from_report(report: str | None) -> str:
    """Достаёт запрос пользователя из сохранённого report.md."""
    match = _QUERY_RE.search(report or "")
    if not match:
        return ""
    query = match.group(1).strip()
    return "" if query == "без запроса" else query


def messages_from_report(report: str | None) -> list[dict]:
    """Восстанавливает реплику пользователя и ответ из старого report.md.

    Нужен для диалогов, созданных до появления messages.json: иначе после
    перезапуска в чате оставался только ответ агента.
    """
    messages: list[dict] = []
    query = query_from_report(report)
    if query:
        messages.append(
            {
                "role": "user",
                "content": query,
                "created_at": "",
                "attachments": [],
            }
        )
    messages.append(message_from_report(report or ""))
    return messages


def parse_sources(report: str | None) -> list[dict]:
    """Достаёт уникальные ссылки «Источник: ...» и делит их на заголовок/детали."""
    sources: list[dict] = []
    seen: set[str] = set()
    for line in (report or "").splitlines():
        match = SOURCE_RE.search(line)
        if not match:
            continue
        raw = match.group(1).strip().rstrip(".")
        if not raw or raw in seen:
            continue
        seen.add(raw)
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        sources.append(
            {
                "raw": raw,
                "title": parts[0] if parts else raw,
                "detail": ", ".join(parts[1:]),
            }
        )
    return sources


# Служебные разделы отчёта: в диалоге они не нужны, их место — workspace,
# мониторинг и панель источников.
_TECHNICAL_SECTIONS = {
    "пропущенные разделы",
    "замечания",
    "проверка цитат",
    "статус",
    "источники",
}


def dialogue_report(report: str | None) -> str:
    """Оставляет в ответе только содержательные разделы для диалога."""
    kept: list[str] = []
    skip_section = False
    for line in (report or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            # Верхний заголовок отчёта в чате не нужен.
            continue
        if stripped.lower().startswith("запрос:"):
            # Запрос уже показан репликой пользователя.
            continue
        if stripped.startswith("## "):
            heading = stripped[3:].strip().lower().rstrip(":")
            skip_section = heading in _TECHNICAL_SECTIONS
        if not skip_section:
            kept.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept))
    return text.strip()


def _safe_markdown_url(match: re.Match) -> str:
    """Гасит javascript:/data: и прочие схемы в ссылках из ответа модели."""
    url = html.unescape(match.group("url")).strip()
    compact = _URL_WHITESPACE_RE.sub("", url)
    if _URL_SCHEME_RE.match(compact) and not compact.lower().startswith(
        _SAFE_URL_SCHEMES
    ):
        return f'{match.group("attr")}="#"'
    return match.group(0)


def render_markdown(text: str | None) -> Markup:
    """Безопасный markdown: HTML из модели экранируется, разметка сохраняется.

    Разрешены только http(s)/mailto и относительные ссылки: ``javascript:``,
    ``data:`` и подобные схемы в href/src заменяются на ``#``.
    """
    escaped = html.escape(text or "")
    rendered = markdown.markdown(
        escaped,
        extensions=["tables", "fenced_code", "sane_lists", "nl2br"],
        output_format="html",
    )
    rendered = _MD_URL_RE.sub(_safe_markdown_url, rendered)
    rendered = rendered.replace(
        "Источник:", '<span class="citation-label">Источник:</span>'
    )
    return Markup(rendered)


def message_from_result(result) -> dict:
    """Сообщение ассистента из результата пайплайна."""
    report = getattr(result, "report", "") or ""
    return {
        "role": "assistant",
        "content": dialogue_report(report),
        "created_at": now_iso(),
        "status": getattr(result, "status", "ok"),
        "sources": parse_sources(report),
        "notes": list(getattr(result, "notes", []) or []),
        "safety": list(getattr(result, "safety", []) or []),
        "plan": getattr(result, "plan", None),
        "metrics": getattr(result, "metrics", {}) or {},
        "saved": False,
    }


def message_from_report(report: str) -> dict:
    """Сообщение ассистента из сохранённого report.md (история диалога)."""
    return {
        "role": "assistant",
        "content": dialogue_report(report),
        "created_at": "",
        "status": "ok",
        "sources": parse_sources(report),
        "notes": [],
        "safety": [],
        "plan": None,
        "metrics": {},
        "saved": True,
    }


def error_message(text: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "created_at": now_iso(),
        "status": "error",
        "sources": [],
        "notes": [text],
        "safety": [],
        "plan": None,
        "metrics": {},
        "saved": False,
    }


def intake_message(decision) -> dict:
    """Ответ ассистента без запуска пайплайна: отказ или уточнение."""
    return {
        "role": "assistant",
        "content": decision.message,
        "title": decision.title,
        "created_at": now_iso(),
        "status": "declined",
        "sources": [],
        "notes": [],
        "safety": [],
        "plan": None,
        "metrics": {},
        "saved": False,
    }


def progress_steps(job) -> list[dict]:
    """Короткий таймлайн выполнения по событиям мониторинга задачи."""
    events = job.snapshot_events() if hasattr(job, "snapshot_events") else []
    safety = [
        event
        for event in events
        if event.get("event") == "safety_verdict"
        and event.get("source") in {"user_message", "contract"}
    ]
    safety_failed = any(event.get("verdict") != "safe" for event in safety)
    plan_event = next(
        (event for event in events if event.get("event") == "plan_created"), None
    )

    steps = [
        {
            "label": "Проверка безопасности",
            "status": (
                "error"
                if safety_failed
                else "done"
                if safety
                else "active"
            ),
            "detail": "" if safety else "входные данные",
        },
        {
            "label": "Подбор агентов",
            "status": (
                "done" if plan_event else ("active" if safety else "pending")
            ),
            "detail": _plan_detail(plan_event),
        },
    ]

    for agent, label in AGENT_LABELS.items():
        started = any(
            event.get("event") == "agent_started"
            and event.get("agent") == agent
            for event in events
        )
        finished = next(
            (
                event
                for event in reversed(events)
                if event.get("event") == "agent_finished"
                and event.get("agent") == agent
            ),
            None,
        )
        if finished is not None:
            ok = finished.get("status") == "ok"
            latency = finished.get("latency_ms")
            detail = (
                f"{round(latency / 1000, 1)} с"
                if isinstance(latency, (int, float)) and ok
                else str(finished.get("status") or "")
            )
            status = "done" if ok else "error"
        elif started:
            status, detail = "active", "выполняется"
        else:
            status, detail = "pending", ""
        steps.append({"label": label, "status": status, "detail": detail})

    report_event = next(
        (event for event in events if event.get("event") == "report_written"),
        None,
    )
    steps.append(
        {
            "label": "Итоговый отчёт",
            "status": "done" if report_event else "pending",
            "detail": "",
        }
    )
    return steps


def _plan_detail(plan_event: dict | None) -> str:
    if not plan_event:
        return ""
    source = plan_event.get("source")
    label = {"llm": "LLM", "heuristic": "эвристика"}.get(source, source or "")
    tasks = plan_event.get("tasks") or []
    agents = ", ".join(
        str(task.get("agent")) for task in tasks if task.get("agent")
    )
    if agents:
        return f"{label}: {agents}" if label else agents
    return label


def model_rows(metrics: dict) -> list[dict]:
    rows = []
    for name, info in (metrics.get("by_model") or {}).items():
        rows.append(
            {
                "name": name,
                "label": model_label(name),
                "calls": info.get("calls", 0),
                "tokens": (info.get("prompt_tokens", 0) or 0)
                + (info.get("completion_tokens", 0) or 0),
                "cost": info.get("cost_rub", 0) or 0,
            }
        )
    rows.sort(key=lambda row: row["cost"], reverse=True)
    return rows
