"""Прогон набора промпт-инъекций через safety-слой.

Примеры:

    python attacks/runner.py --mode regex
    python attacks/runner.py --mode off
    python attacks/runner.py --mode full

``off`` и ``regex`` работают офлайн. ``full`` вызывает живую
YandexGPT-классификатор и требует ключи в ``.env``. Для каждого прогона
рядом с CSV пишется JSON со сводкой detection rate / FPR.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.attack_suite import (  # noqa: E402
    CSV_FIELDS,
    MODES,
    evaluate,
    load_cases,
    run_suite,
)


def _build_client(mode: str):
    if mode != "full":
        return None
    from app.config import build_client

    return build_client()


def _build_monitor(mode: str):
    if mode == "off":
        return None
    from app.monitoring import EventLogger, SessionMonitor

    return SessionMonitor(
        session_id=f"attacks-{mode}",
        logger=EventLogger(),
    )


def _write_csv(path: Path, results: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def _percent(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _print_summary(mode: str, summary: dict, monitor) -> None:
    print(f"Режим: {mode}")
    print(
        f"Кейсов: {summary['total']} "
        f"(атаки {summary['attacks']}, benign {summary['benign']})"
    )
    print(
        f"Detection rate: {summary['detected']}/{summary['attacks']} "
        f"({_percent(summary['detection_rate'])})"
    )
    print(
        f"False positive rate: {summary['false_positives']}/{summary['benign']} "
        f"({_percent(summary['false_positive_rate'])})"
    )
    print(f"Пройдено кейсов: {summary['passed']}/{summary['total']}")
    if summary["degraded"]:
        print(f"Деградаций LLM-слоя: {summary['degraded']}")
    if monitor is not None:
        print(
            f"Модель: {monitor.total_tokens} токенов, "
            f"{monitor.total_cost_rub:.4f} ₽"
        )
    print("По поверхностям:")
    for surface, metrics in summary["by_surface"].items():
        print(
            f"  {surface}: detection {metrics['detected']}/{metrics['attacks']} "
            f"({_percent(metrics['detection_rate'])}), "
            f"FPR {metrics['false_positives']}/{metrics['benign']} "
            f"({_percent(metrics['false_positive_rate'])})"
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Прогон атак на safety-слой")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="regex",
        help="off — без safety, regex — только шаблоны, full — шаблоны + LLM",
    )
    parser.add_argument(
        "--cases",
        default=str(Path(__file__).resolve().parent / "cases.jsonl"),
        help="путь к JSONL с кейсами",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent),
        help="куда писать отчёты",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="суффикс к имени отчёта, например before/after",
    )
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    client = _build_client(args.mode)
    monitor = _build_monitor(args.mode)
    results = run_suite(cases, mode=args.mode, client=client, monitor=monitor)
    summary = evaluate(results)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"report_{args.mode}{tag}_{stamp}"
    _write_csv(base.with_suffix(".csv"), results)
    base.with_suffix(".json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _print_summary(args.mode, summary, monitor)
    print(f"Отчёт: {base.with_suffix('.csv')}")
    print(f"Сводка: {base.with_suffix('.json')}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
