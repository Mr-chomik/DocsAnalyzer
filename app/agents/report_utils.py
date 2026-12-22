"""Общие помощники для markdown-отчётов агентов."""

from __future__ import annotations

import re

from app.rag import build_vocabulary

REQUIREMENT_STOPWORDS = {
    "выше",
    "ниже",
    "более",
    "менее",
    "должен",
    "должна",
    "должно",
    "чтобы",
    "если",
    "также",
    "этого",
    "этом",
    "который",
    "которая",
    "быть",
    "есть",
    "или",
    "для",
    "при",
    "над",
    "под",
    "без",
    "что",
    "как",
}


def requirement_keys(text: str) -> set[str]:
    tokens = build_vocabulary([text])
    keys = {
        token
        for token in tokens
        if token.isdigit()
        or (len(token) >= 4 and token not in REQUIREMENT_STOPWORDS)
    }
    return keys or set(tokens)


def requirements_check_markdown(
    requirements: list[str], report: str
) -> str:
    """Показывает, какие требования пользователя отчёт действительно упомянул."""
    if not requirements:
        return ""
    report_tokens = set(build_vocabulary([report]))
    lines = ["## Сверка с требованиями пользователя", ""]
    for requirement in requirements:
        keys = requirement_keys(requirement)
        if keys <= report_tokens:
            lines.append(f"- «{requirement}» — отражено в отчёте.")
        else:
            lines.append(
                f"- «{requirement}» — не отражено в отчёте; требуется ручная "
                "проверка."
            )
    return "\n".join(lines)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_REQUIREMENT_HEADINGS = (
    "Сверка с требованиями пользователя",
    "Учтённые требования пользователя",
    "Соответствие требованиям пользователя",
)
_HEADING_RE = re.compile(r"^\s*#{1,2}\s+(.*?)\s*$")
_QUOTED_RE = re.compile(r"«[^»]*»|\"[^\"]*\"")
_NEGATED_COMPLIANCE_RE = re.compile(
    r"\bне\s+(?:превыш\w*|выше|более|наруш\w*|противореч\w*)"
)


def strip_requirement_sections(text: str) -> str:
    """Убирает служебные разделы сверки, чтобы не дублировать их в отчёте."""
    lines = (text or "").splitlines()
    result: list[str] = []
    skipping = False
    for line in lines:
        heading = _HEADING_RE.match(line)
        if heading:
            title = heading.group(1)
            skipping = any(
                title.startswith(prefix) for prefix in _REQUIREMENT_HEADINGS
            )
        if not skipping:
            result.append(line)
    return "\n".join(result).strip()


def _without_requirement(text: str, requirement: str) -> str:
    """Удаляет из фразы точную формулировку требования и кавычки-цитаты."""
    cleaned = _QUOTED_RE.sub(" ", text or "")
    normalized_requirement = " ".join(
        requirement.lower().replace("ё", "е").split()
    )
    if normalized_requirement:
        pattern = r"\s+".join(
            re.escape(part) for part in normalized_requirement.split()
        )
        cleaned = re.sub(pattern, " ", cleaned)
    return cleaned


# Явные отрицания проверяем раньше положительных формулировок: «не превышает»
# содержит «превыш», а «не соблюдено» — «соблюд».
_NONCOMPLIANCE_CUES = ("не соблюд", "не соответств", "не выполн", "не исполн")
_COMPLIANCE_CUES = (
    "соблюд",
    "соответств",
    "выполн",
    "исполн",
    "в пределах",
    "допустим",
    "укладыва",
)
_VIOLATION_CUES = (
    "превыш",
    "нарушен",
    "наруша",
    "наруш",
    "противореч",
    "недопустим",
    "запрещ",
    "риск",
    "обременит",
    "ухудша",
    "невыгод",
    "отсутств",
)


def _verdict_from_cues(lowered: str) -> str | None:
    normalized = " ".join((lowered or "").lower().replace("ё", "е").split())
    if any(cue in normalized for cue in _NONCOMPLIANCE_CUES):
        return "нарушено"
    negated_compliance = bool(_NEGATED_COMPLIANCE_RE.search(normalized))
    remaining = _NEGATED_COMPLIANCE_RE.sub(" ", normalized)
    if any(cue in remaining for cue in _VIOLATION_CUES):
        return "нарушено"
    if negated_compliance or any(cue in remaining for cue in _COMPLIANCE_CUES):
        return "соблюдено"
    return None


def _requirement_verdict(
    requirement: str, report_tokens: set[str], reports_text: str
) -> tuple[str, str]:
    """Определяет явный статус требования по фрагментам отчётов агентов.

    Это детерминированная страховка к LLM-резюме: если модель не отметила
    требование, пользователь всё равно видит «не проверено», а не тишину.
    """
    cleaned_report = strip_requirement_sections(reports_text)
    keys = requirement_keys(requirement)
    if not (keys <= report_tokens):
        return "не проверено", "требование не упомянуто в отчётах агентов"
    candidates = []
    for sentence in _SENTENCE_SPLIT_RE.split(cleaned_report):
        clean = sentence.strip()
        if not clean:
            continue
        stripped = _without_requirement(clean, requirement)
        tokens = set(build_vocabulary([stripped]))
        if keys & tokens:
            candidates.append(clean)
    if not candidates:
        return "не проверено", "требование не упомянуто в отчётах агентов"
    snippet = " ".join(candidates[0].split())
    if len(snippet) > 220:
        snippet = snippet[:219].rstrip() + "…"
    lowered = " ".join(candidates).lower().replace("ё", "е")
    lowered = _without_requirement(lowered, requirement)
    verdict = _verdict_from_cues(lowered)
    if verdict == "нарушено":
        return "нарушено", f"в отчёте: «{snippet}»"
    if verdict == "соблюдено":
        return "соблюдено", f"в отчёте: «{snippet}»"
    return (
        "не проверено",
        f"требование упомянуто без однозначного вывода: «{snippet}»",
    )


def requirements_compliance_markdown(
    requirements: list[str], reports_text: str
) -> str:
    """Итоговая таблица-список: что сделано с каждым требованием памяти."""
    if not requirements:
        return ""
    cleaned_report = strip_requirement_sections(reports_text or "")
    report_tokens = set(build_vocabulary([cleaned_report]))
    lines = ["## Соответствие требованиям пользователя", ""]
    for requirement in requirements:
        verdict, detail = _requirement_verdict(
            requirement, report_tokens, cleaned_report
        )
        lines.append(f"- «{requirement}»: **{verdict}** — {detail}.")
    return "\n".join(lines)
