"""Black-box evaluator for the existing production LangGraph agent."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from evaluation.ground_truth import EvaluationCase
from evaluation.metrics import (
    exact_set_match,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    safe_mean,
)


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    """One deterministic evaluation output and its measured latency."""

    report: dict[str, Any]


class EndToEndEvaluator:
    """Evaluate the existing graph by invoking its public black-box entry point."""

    def __init__(self, agent: Any, *, retrieval_k: int = 10) -> None:
        if not callable(getattr(agent, "invoke", None)):
            raise TypeError("agent must expose an invoke(original_query) method.")
        if retrieval_k <= 0:
            raise ValueError("retrieval_k must be positive.")
        self._agent = agent
        self._retrieval_k = retrieval_k

    def evaluate(
        self,
        cases: Sequence[EvaluationCase],
        *,
        dataset_version: str,
    ) -> EvaluationRun:
        """Execute every case and calculate only evidence-backed metrics."""
        case_reports: list[dict[str, Any]] = []
        for case in cases:
            case_reports.append(self._evaluate_case(case))
        return EvaluationRun(
            report=self._aggregate(
                case_reports,
                dataset_version=dataset_version,
            )
        )

    def _evaluate_case(self, case: EvaluationCase) -> dict[str, Any]:
        started = time.perf_counter()
        state: Mapping[str, Any] = {}
        exception: dict[str, str] | None = None
        try:
            state = self._agent.invoke(case.question)
        except Exception as exc:
            exception = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        processed = state.get("processed_query")
        retrieved = tuple(state.get("retrieval_results", ()))
        reranked = tuple(state.get("reranked_results", ()))
        validated = state.get("validated_evidence")
        answer = state.get("final_answer") or state.get("generated_answer")
        citation_validation = state.get("citation_validation")

        retrieved_ids = self._chunk_ids(reranked or retrieved)
        valid_items = tuple(
            getattr(validated, "valid_evidence_items", ()) if validated else ()
        )
        validated_ids = tuple(item.chunk_id for item in valid_items)
        citation_errors = tuple(
            getattr(issue.code, "value", str(issue.code))
            for issue in getattr(citation_validation, "errors", ())
        )

        checks: dict[str, bool | None] = {
            "intent": None,
            "tickers": None,
            "fiscal_years": None,
            "comparison": None,
            "insufficient_evidence": None,
            "citation_validity": None,
            "company_attribution": None,
            "fiscal_year_attribution": None,
            "numerical_correctness": None,
        }
        if processed is not None:
            if case.expected_intent is not None:
                checks["intent"] = processed.intent == case.expected_intent
            if case.expected_tickers:
                checks["tickers"] = bool(
                    exact_set_match(
                        processed.metadata.tickers,
                        case.expected_tickers,
                    )
                )
            if case.expected_fiscal_years:
                checks["fiscal_years"] = bool(
                    exact_set_match(
                        processed.metadata.fiscal_years,
                        case.expected_fiscal_years,
                    )
                )
            if case.expected_comparison is not None:
                checks["comparison"] = (
                    processed.metadata.is_comparison == case.expected_comparison
                )
        if answer is not None:
            checks["insufficient_evidence"] = (
                bool(answer.insufficient_evidence)
                == case.expected_insufficient_evidence
            )
        if citation_validation is not None:
            checks["citation_validity"] = bool(citation_validation.is_valid)
            checks["company_attribution"] = self._citation_company_check(
                answer,
                case,
            )
            checks["fiscal_year_attribution"] = self._citation_year_check(
                answer,
                case,
            )
        checks["numerical_correctness"] = self._numeric_check(answer, case)

        retrieval_metrics: dict[str, float] | None = None
        if case.expected_evidence_ids:
            retrieval_metrics = {
                "hit_at_k": hit_at_k(
                    retrieved_ids,
                    case.expected_evidence_ids,
                    self._retrieval_k,
                ),
                "precision_at_k": precision_at_k(
                    retrieved_ids,
                    case.expected_evidence_ids,
                    self._retrieval_k,
                ),
                "recall_at_k": recall_at_k(
                    retrieved_ids,
                    case.expected_evidence_ids,
                    self._retrieval_k,
                ),
                "mrr": reciprocal_rank(
                    retrieved_ids,
                    case.expected_evidence_ids,
                ),
                "ndcg_at_k": ndcg_at_k(
                    retrieved_ids,
                    case.expected_evidence_ids,
                    self._retrieval_k,
                ),
            }

        measured_checks = [value for value in checks.values() if value is not None]
        passed = (
            exception is None
            and state.get("status") == "completed"
            and all(measured_checks)
        )
        failure_stage = self._failure_stage(state, exception, checks)
        return {
            "id": case.id,
            "question": case.question,
            "dataset_kind": case.dataset_kind,
            "passed": passed,
            "stage_of_failure": failure_stage,
            "checks": checks,
            "retrieval_metrics": retrieval_metrics,
            "expected": case.model_dump(mode="json"),
            "actual": {
                "status": state.get("status"),
                "detected_intent": self._enum_value(
                    getattr(processed, "intent", None)
                ),
                "detected_tickers": list(
                    getattr(getattr(processed, "metadata", None), "tickers", ())
                ),
                "detected_fiscal_years": list(
                    getattr(
                        getattr(processed, "metadata", None),
                        "fiscal_years",
                        (),
                    )
                ),
                "retrieved_evidence_ids": list(retrieved_ids),
                "validated_evidence_ids": list(validated_ids),
                "generated_answer": getattr(answer, "answer_text", None),
                "citation_errors": list(citation_errors),
                "insufficient_evidence": getattr(
                    answer,
                    "insufficient_evidence",
                    None,
                ),
            },
            "latency_ms": round(elapsed_ms, 3),
            "exception": exception,
        }

    @staticmethod
    def _chunk_ids(results: Sequence[Any]) -> tuple[str, ...]:
        output: list[str] = []
        for result in results:
            chunk_id = result.chunk.chunk_id
            if chunk_id not in output:
                output.append(chunk_id)
        return tuple(output)

    @staticmethod
    def _citation_company_check(
        answer: Any,
        case: EvaluationCase,
    ) -> bool | None:
        if answer is None or not case.expected_tickers:
            return None
        cited = {citation.ticker for citation in answer.citations}
        if answer.insufficient_evidence:
            return cited.issubset(set(case.expected_tickers))
        return set(case.expected_tickers).issubset(cited)

    @staticmethod
    def _citation_year_check(
        answer: Any,
        case: EvaluationCase,
    ) -> bool | None:
        if answer is None or not case.expected_fiscal_years:
            return None
        cited = {citation.fiscal_year for citation in answer.citations}
        if answer.insufficient_evidence:
            return cited.issubset(set(case.expected_fiscal_years))
        return set(case.expected_fiscal_years).issubset(cited)

    @staticmethod
    def _numeric_check(answer: Any, case: EvaluationCase) -> bool | None:
        numeric_facts = [
            fact for fact in case.expected_facts if fact.numeric_value is not None
        ]
        if not numeric_facts:
            return None
        if answer is None:
            return False
        text = answer.answer_text.lower()
        for fact in numeric_facts:
            expected = float(fact.numeric_value)
            candidates = EndToEndEvaluator._numbers(text)
            if not any(
                math.isclose(
                    candidate,
                    expected,
                    rel_tol=0.0,
                    abs_tol=fact.tolerance,
                )
                for candidate in candidates
            ):
                return False
            if fact.unit and fact.unit.lower() not in text:
                return False
        return True

    @staticmethod
    def _numbers(text: str) -> tuple[float, ...]:
        import re

        values: list[float] = []
        for match in re.finditer(r"(?<![A-Za-z0-9])[-+]?\d[\d,]*(?:\.\d+)?", text):
            try:
                values.append(float(match.group(0).replace(",", "")))
            except ValueError:
                continue
        return tuple(values)

    @staticmethod
    def _failure_stage(
        state: Mapping[str, Any],
        exception: dict[str, str] | None,
        checks: Mapping[str, bool | None],
    ) -> str | None:
        if exception:
            return "runtime"
        if state.get("status") != "completed":
            return str(state.get("status") or "graph")
        for stage, passed in checks.items():
            if passed is False:
                return stage
        return None

    @staticmethod
    def _enum_value(value: object) -> object:
        return getattr(value, "value", value)

    @staticmethod
    def _aggregate(
        cases: Sequence[dict[str, Any]],
        *,
        dataset_version: str,
    ) -> dict[str, Any]:
        metric_values: dict[str, list[float]] = defaultdict(list)
        check_values: dict[str, list[float]] = defaultdict(list)
        by_intent: dict[str, dict[str, int]] = defaultdict(
            lambda: {"total": 0, "passed": 0}
        )
        for case in cases:
            intent = (
                case["expected"].get("expected_intent")
                or case["actual"].get("detected_intent")
                or "unspecified"
            )
            by_intent[str(intent)]["total"] += 1
            by_intent[str(intent)]["passed"] += int(case["passed"])
            for name, value in case["checks"].items():
                if value is not None:
                    check_values[name].append(float(value))
            if case["retrieval_metrics"]:
                for name, value in case["retrieval_metrics"].items():
                    metric_values[name].append(float(value))
        return {
            "dataset_version": dataset_version,
            "dataset_size": len(cases),
            "evaluation_kind_counts": {
                kind: sum(case["dataset_kind"] == kind for case in cases)
                for kind in ("real_sec_10k", "synthetic_fixture")
            },
            "summary": {
                "total_questions": len(cases),
                "completed_questions": sum(
                    case["actual"]["status"] == "completed" for case in cases
                ),
                "passed_questions": sum(case["passed"] for case in cases),
                "failed_questions": sum(not case["passed"] for case in cases),
                "insufficient_evidence_questions": sum(
                    bool(case["actual"]["insufficient_evidence"])
                    for case in cases
                ),
                "runtime_errors": sum(case["exception"] is not None for case in cases),
            },
            "query_and_answer_metrics": {
                name: safe_mean(values)
                for name, values in sorted(check_values.items())
            },
            "retrieval_metrics": {
                name: safe_mean(values)
                for name, values in sorted(metric_values.items())
            },
            "retrieval_ground_truth_question_count": sum(
                case["retrieval_metrics"] is not None for case in cases
            ),
            "per_intent": dict(sorted(by_intent.items())),
            "latency_ms": {
                "mean_total": safe_mean(
                    [float(case["latency_ms"]) for case in cases]
                ),
                "maximum_total": max(
                    (float(case["latency_ms"]) for case in cases),
                    default=None,
                ),
            },
            "failures": [case for case in cases if not case["passed"]],
            "insufficient_evidence_cases": [
                case
                for case in cases
                if case["actual"]["insufficient_evidence"]
            ],
            "cases": list(cases),
        }
