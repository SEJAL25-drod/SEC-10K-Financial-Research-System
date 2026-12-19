"""Resumable runner for the 64-question SEC 10-K evaluation suite."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.provider_retry import (
    ProviderAttemptsExhaustedError,
    RequestTooLargeError,
)
from evaluation.scoring import score_test_case
from evaluation.serialization import to_serializable
from scripts.run_agent import create_agent

ROOT = Path(__file__).resolve().parent
QUESTIONS_PATH = ROOT / "questions.json"
RESULTS_DIR = ROOT / "results"
RAW_PATH = RESULTS_DIR / "raw_results.jsonl"
SCORED_PATH = RESULTS_DIR / "scored_results.json"
CSV_PATH = RESULTS_DIR / "scored_results.csv"
SUMMARY_PATH = RESULTS_DIR / "summary.json"
SCORING_VERSION = "2.0"


def load_questions() -> list[dict[str, Any]]:
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("questions.json must contain a JSON list.")
    return data


def load_latest_raw() -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not RAW_PATH.exists():
        return latest
    for line in RAW_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["id"]] = record
    return latest


def append_raw(record: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with RAW_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def execute(agent: Any, case: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    # Do not retry agent.invoke() here: that repeats retrieval, reranking,
    # context construction and generation. Provider retries are bounded at
    # the Groq transport layer instead.
    state = agent.invoke(case["question"])
    attempts = 1
    elapsed = time.perf_counter() - started
    print(f"AGENT_EXECUTION_COMPLETE id={case['id']} elapsed_seconds={elapsed:.3f}")
    return {
        "id": case["id"], "category": case["category"], "question": case["question"],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "scoring_version": SCORING_VERSION,
        "execution_status": "completed", "execution_attempts": attempts,
        "latency_seconds": round(elapsed, 3),
        "state": to_serializable(state, strict=False),
        "exception_type": None, "exception_message": None,
    }


def error_record(case: dict[str, Any], exc: Exception, status: str) -> dict[str, Any]:
    return {
        "id": case["id"], "category": case["category"], "question": case["question"],
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "scoring_version": SCORING_VERSION,
        "execution_status": status,
        "execution_attempts": getattr(exc, "attempts", None),
        "latency_seconds": None, "state": None,
        "exception_type": type(exc).__name__, "exception_message": str(exc),
    }


def select(cases: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.id:
        cases = [case for case in cases if case["id"] == args.id]
    if args.category:
        cases = [case for case in cases if case["category"] == args.category]
    if args.batch:
        cases = [case for case in cases if case.get("batch") == args.batch]
    return cases[: args.limit] if args.limit is not None else cases


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    value = ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)
    return round(value, 3)


def write_reports(cases: list[dict[str, Any]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    latest = load_latest_raw()
    scored = [score_test_case(case, latest[case["id"]]) for case in cases if case["id"] in latest]
    SCORED_PATH.write_text(json.dumps(scored, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    columns = [
        "id", "category", "question", "execution_status", "final_grade",
        "ticker_pass", "year_pass", "intent_pass", "metric_pass",
        "router_coverage_pass", "reranker_coverage_pass", "context_coverage_pass",
        "value_pass", "attribution_pass", "company_answer_coverage_pass",
        "explanation_pass", "category_mapping_pass", "citation_pass",
        "missing_evidence_handling_pass", "requirement_completeness_pass", "agent_retry_count", "execution_attempts",
        "latency_seconds", "failure_reasons", "informational_reasons",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for item in scored:
            row = dict(item)
            row["failure_reasons"] = " | ".join(item.get("failure_reasons", ()))
            row["informational_reasons"] = " | ".join(item.get("informational_reasons", ()))
            writer.writerow(row)
    grades: dict[str, int] = {}
    for item in scored:
        grade = item.get("final_grade", "ERROR")
        grades[grade] = grades.get(grade, 0) + 1
    latencies = [float(item["latency_seconds"]) for item in scored if item.get("latency_seconds") is not None]
    summary = {
        "scoring_version": SCORING_VERSION,
        "total_scored": len(scored), "grades": grades,
        "average_latency_seconds": round(statistics.mean(latencies), 3) if latencies else None,
        "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else None,
        "p90_latency_seconds": _percentile(latencies, 0.90),
        "p95_latency_seconds": _percentile(latencies, 0.95),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the production SEC 10-K LangGraph agent.")
    parser.add_argument("--id")
    parser.add_argument("--category")
    parser.add_argument("--batch")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--pause-seconds", type=float, default=2.0)
    return parser.parse_args()


def is_terminal_success(record: dict[str, Any]) -> bool:
    if record.get("execution_status") != "completed":
        return False
    status = str((record.get("state") or {}).get("status", "")).casefold()
    return status in {"completed", "unsupported_scope"}


def main() -> int:
    args = parse_args()
    all_cases = load_questions()
    cases = select(all_cases, args)
    if not cases:
        print("No questions matched the supplied filters.")
        return 1
    existing = load_latest_raw()
    if not args.score_only:
        agent = create_agent()
        for index, case in enumerate(cases, start=1):
            case_id = case["id"]
            previous = existing.get(case_id)
            if not args.force and previous is not None and is_terminal_success(previous):
                print(f"[{index}/{len(cases)}] Skipping successful {case_id}.")
                continue
            print(f"[{index}/{len(cases)}] Running {case_id}: {case['question']}")
            try:
                record = execute(agent, case)
            except RequestTooLargeError as exc:
                record = error_record(case, exc, "request_too_large")
            except ProviderAttemptsExhaustedError as exc:
                status = "provider_rate_limited" if exc.classification == "provider_rate_limited" else "provider_transient_exhausted"
                record = error_record(case, exc, status)
                append_raw(record)
                existing[case_id] = record
                print(f"{status} persisted. Progress was saved; stopping safely.")
                break
            except Exception as exc:
                record = error_record(case, exc, "error")
            append_raw(record)
            existing[case_id] = record
            time.sleep(max(0.0, args.pause_seconds))
    write_reports(all_cases)
    print(f"Reports written to: {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
