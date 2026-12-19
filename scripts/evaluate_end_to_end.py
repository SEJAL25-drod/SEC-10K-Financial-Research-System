"""Run black-box evaluation against the existing production LangGraph agent."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluator import EndToEndEvaluator
from evaluation.ground_truth import load_evaluation_cases
from evaluation.reporting import write_reports


def load_factory(specification: str) -> Callable[[], Any]:
    """Load a configured production agent factory as module:function."""
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError(
            "EVALUATION_AGENT_FACTORY must use 'module:function' syntax."
        )
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute)
    if not callable(factory):
        raise TypeError("Configured agent factory is not callable.")
    return factory


def write_blocked_report(reason: str) -> None:
    report = {
        "dataset_version": "unavailable",
        "dataset_size": 0,
        "status": "REAL SEC 10-K EVALUATION BLOCKED",
        "reason": reason,
        "summary": {
            "total_questions": 0,
            "completed_questions": 0,
            "passed_questions": 0,
            "failed_questions": 0,
            "insufficient_evidence_questions": 0,
            "runtime_errors": 0,
        },
        "query_and_answer_metrics": {},
        "retrieval_metrics": {},
        "retrieval_ground_truth_question_count": 0,
        "per_intent": {},
        "latency_ms": {"mean_total": None, "maximum_total": None},
        "failures": [],
        "insufficient_evidence_cases": [],
        "cases": [],
    }
    write_reports(report, PROJECT_ROOT / "evaluation" / "reports")


def main() -> int:
    dataset_path = PROJECT_ROOT / "evaluation" / "datasets" / "sec_10k_questions.jsonl"
    cases = load_evaluation_cases(dataset_path)
    real_cases = tuple(case for case in cases if case.dataset_kind == "real_sec_10k")
    if not real_cases:
        reason = (
            "No real_sec_10k evaluation records are available. Populate the "
            "dataset from actual indexed SEC 10-K chunks and verify evidence IDs."
        )
        write_blocked_report(reason)
        print("REAL SEC 10-K EVALUATION BLOCKED")
        print(reason)
        return 0

    factory_spec = os.getenv("EVALUATION_AGENT_FACTORY")
    if not factory_spec:
        reason = (
            "EVALUATION_AGENT_FACTORY is not configured. Set it to the existing "
            "production composition factory using module:function syntax."
        )
        write_blocked_report(reason)
        print("REAL SEC 10-K EVALUATION BLOCKED")
        print(reason)
        return 0

    try:
        agent = load_factory(factory_spec)()
        evaluator = EndToEndEvaluator(agent)
        run = evaluator.evaluate(
            real_cases,
            dataset_version=os.getenv("EVALUATION_DATASET_VERSION", "1.0.0"),
        )
        write_reports(run.report, PROJECT_ROOT / "evaluation" / "reports")
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("END-TO-END EVALUATION FAILED")
        return 1

    print("END-TO-END EVALUATION COMPLETED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
