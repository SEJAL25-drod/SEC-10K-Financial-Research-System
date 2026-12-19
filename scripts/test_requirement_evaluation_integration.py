"""Synthetic-only integration tests; no real SEC facts or API calls."""
from __future__ import annotations

from evaluation.requirement_completeness_adapter import evaluate_completeness
from validation.requirement_completeness_validator import RequirementCompletenessValidator
from types import SimpleNamespace as NS


def state(*, text="AAA 2024 revenue was $100 million.", year=2024):
    evidence = {"chunk_id": "c1", "chunk": {"title": "", "content": "AAA 2024 revenue was $100 million.", "metadata": {"ticker": "AAA", "fiscal_year": 2024}}}
    return {
        "processed_query": {"metadata": {"tickers": ["AAA"], "fiscal_years": [year]},
                            "requirements": {"requirements": [{"requirement_type": "numerical", "metric_families": ["revenue"]}]}},
        "validated_evidence": {"valid_evidence_items": [evidence]},
        "final_answer": {"answer_text": text, "claims": [{"text": text, "citation_numbers": [1]}],
                         "citations": [{"citation_number": 1, "chunk_id": "c1"}],
                         "grounding_status": "grounded", "insufficient_evidence": False},
        "citation_validation": {"is_valid": True},
    }


def test_serialized_claim_with_chunk_id_is_complete():
    result, reason = evaluate_completeness(state())
    assert reason is None
    assert result["is_complete"] is True


def test_missing_metric_in_cited_claim_is_incomplete():
    result, _ = evaluate_completeness(state(text="AAA 2024 expenses were $100 million."))
    assert result["is_complete"] is False
    assert result["omitted_available_requirement_ids"]


def test_historical_year_mention_is_not_evidence_coverage():
    chunk = NS(content="AAA 2023 and 2024 revenue", title="", metadata=NS(fiscal_year=2024))
    assert RequirementCompletenessValidator._evidence_years(chunk) == frozenset({2024})


def test_missing_structured_requirements_is_not_evaluated():
    record = state()
    del record["processed_query"]["requirements"]
    result, reason = evaluate_completeness(record)
    assert result is None and "not evaluated" in reason
