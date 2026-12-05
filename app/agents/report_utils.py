"""Общие помощники для markdown-отчётов агентов."""

from __future__ import annotations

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
