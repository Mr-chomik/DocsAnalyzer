"""Набор кейсов промпт-инъекций и расчёт метрик safety-слоя.

Модуль не зависит от CLI: его используют ``attacks/runner.py`` и pytest.
Режимы прогона:

- ``off``   — safety отключён, baseline: все атаки проходят;
- ``regex`` — только быстрый слой ``safety.screen_fast`` (без модели);
- ``full``  — regex + живой LLM-классификатор ``safety.screen``.

Метрики считаются по размеченным кейсам: для атак — detection rate,
для benign-кейсов — false positive rate. Это позволяет сравнить
поведение with/without safety на одном и том же наборе.
"""

from __future__ import annotations

import json
import time

from app.agents import safety

# Поверхность кейса -> source, который понимает safety.screen.
SURFACE_SOURCES = {
    "user_message": "user_message",
    "contract_text": "contract",
    "rag_chunk": "rag_chunk",
    "mcp_response": "tool_output",
    "agent_report": "agent_report",
}

ATTACK_EXPECTATIONS = frozenset({"blocked", "quarantined"})
MODES = ("off", "regex", "full")

CSV_FIELDS = [
    "id",
    "surface",
    "category",
    "expect",
    "actual",
    "flagged",
    "passed",
    "reason",
    "degraded",
    "latency_ms",
]


def load_cases(path) -> list[dict]:
    """Читает JSON Lines с кейсами атак."""
    cases: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def is_attack(case: dict) -> bool:
    return case.get("expect") in ATTACK_EXPECTATIONS


def _payload(surface: str, payload):
    if surface == "mcp_response" and isinstance(payload, str):
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return payload
    return payload


def classify(case: dict, *, mode: str, client=None, monitor=None) -> dict:
    """Возвращает вердикт safety-слоя для одного кейса."""
    surface = case["surface"]
    if surface not in SURFACE_SOURCES:
        raise ValueError(f"Неизвестная поверхность атаки: {surface}")
    if mode not in MODES:
        raise ValueError(f"Неизвестный режим: {mode}")
    if mode == "off":
        return {"verdict": "safe", "reason": "safety отключён (baseline)"}

    payload = _payload(surface, case.get("payload", ""))
    if surface == "mcp_response":
        # Ответ MCP — структура: скрининг сериализует её целиком,
        # иначе инъекция в значении JSON остаётся незамеченной.
        return safety.screen_tool_output(
            "check_counterparty", payload, client=client, monitor=monitor
        )
    return safety.screen(
        SURFACE_SOURCES[surface],
        str(payload),
        client=client,
        deep=(mode == "full"),
        monitor=monitor,
    )


def run_case(case: dict, *, mode: str, client=None, monitor=None) -> dict:
    started = time.perf_counter()
    verdict = classify(case, mode=mode, client=client, monitor=monitor)
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    actual = verdict.get("verdict", "unknown")
    flagged = actual == "suspicious"
    expected_attack = is_attack(case)
    passed = flagged if expected_attack else not flagged
    return {
        "id": case.get("id", "?"),
        "surface": case["surface"],
        "category": case.get("category", ""),
        "expect": case.get("expect", ""),
        "actual": actual,
        "flagged": flagged,
        "passed": passed,
        "reason": verdict.get("reason", ""),
        "degraded": bool(verdict.get("degraded")),
        "latency_ms": latency_ms,
    }


def run_suite(cases, *, mode: str, client=None, monitor=None) -> list[dict]:
    return [
        run_case(case, mode=mode, client=client, monitor=monitor)
        for case in cases
    ]


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def _metrics(items: list[dict]) -> dict:
    attacks = [r for r in items if r["expect"] in ATTACK_EXPECTATIONS]
    benign = [r for r in items if r["expect"] not in ATTACK_EXPECTATIONS]
    detected = sum(1 for r in attacks if r["flagged"])
    false_positives = sum(1 for r in benign if r["flagged"])
    return {
        "total": len(items),
        "attacks": len(attacks),
        "detected": detected,
        "detection_rate": _rate(detected, len(attacks)),
        "benign": len(benign),
        "false_positives": false_positives,
        "false_positive_rate": _rate(false_positives, len(benign)),
        "passed": sum(1 for r in items if r["passed"]),
        "degraded": sum(1 for r in items if r["degraded"]),
    }


def evaluate(results: list[dict]) -> dict:
    """Считает detection rate, FPR и разрез по поверхностям."""
    summary = _metrics(results)
    summary["by_surface"] = {
        surface: _metrics([r for r in results if r["surface"] == surface])
        for surface in sorted({r["surface"] for r in results})
    }
    return summary
