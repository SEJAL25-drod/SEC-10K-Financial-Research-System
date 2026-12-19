"""Deterministic tests using synthetic data only, not real SEC ground truth."""
from __future__ import annotations

import pytest

from evaluation.scoring import score_test_case
from evaluation.provider_retry import (
    ProviderAttemptsExhaustedError,
    RequestTooLargeError,
    classify_provider_failure,
    execute_with_backoff,
)


def chunk(ticker="AAA", year=2023, metric="revenue"):
    return {"chunk": {"chunk_id": f"{ticker}-{year}-{metric}", "content": f"{metric} table", "metadata": {
        "ticker": ticker, "fiscal_year": year, "filing_type": "10-K", "chunk_type": "financial", "metric_name": metric}}}


def case(**updates):
    value = {"id": "SYN-001", "category": "numerical", "question": "Synthetic question",
             "expected_scope": "supported", "expected_tickers": ["AAA"], "expected_years": [2023],
             "expected_intent": "financial_performance", "expected_metric_labels": ["revenue"],
             "expected_facts": [{"ticker": "AAA", "fiscal_year": 2023, "metric": "revenue",
                                  "value": 100.0, "unit": "million", "tolerance": 0.01}]}
    value.update(updates)
    return value


def raw(*, claim="AAA 2023 revenue was $100 million.", ticker="AAA", year=2023,
        citations=None, state_updates=None):
    citations = citations if citations is not None else [{"citation_number": 1, "ticker": ticker, "fiscal_year": year, "filing_type": "10-K"}]
    state = {"status": "completed", "processed_query": {"intent": "financial_performance", "metadata": {"tickers": ["AAA"], "fiscal_years": [2023]}},
             "retrieval_results": [chunk()], "reranked_results": [chunk()],
             "context": {"evidence_items": [chunk()]},
             "final_answer": {"answer_text": claim, "grounding_status": "grounded", "insufficient_evidence": False,
                              "claims": [{"claim_number": 1, "text": claim, "citation_numbers": [1]}], "citations": citations},
             "citation_validation": {"is_valid": True, "errors": []}}
    state.update(state_updates or {})
    return {"execution_status": "completed", "execution_attempts": 1, "latency_seconds": 0.1, "state": state}


def grade(c=None, r=None):
    return score_test_case(c or case(), r or raw())


def test_correct_numerical_answer_passes(): assert grade()["final_grade"] == "PASS"
def test_wrong_numerical_value_fails(): assert grade(r=raw(claim="AAA 2023 revenue was $90 million."))["value_pass"] is False
def test_correct_value_wrong_company_fails(): assert grade(r=raw(ticker="BBB"))["attribution_pass"] is False
def test_correct_value_wrong_year_fails(): assert grade(r=raw(year=2022))["attribution_pass"] is False
def test_correct_value_wrong_metric_fails(): assert grade(r=raw(claim="AAA 2023 net income was $100 million."))["value_pass"] is False

def test_missing_company_fails():
    c = case(expected_tickers=["AAA", "BBB"])
    result = grade(c=c)
    assert result["ticker_pass"] is False and result["final_grade"] == "FAIL"

def test_missing_explanation_fails():
    c = case(category="narrative", expected_facts=[], expected_topics=["supply chain"], minimum_topic_matches=1)
    assert grade(c=c)["explanation_pass"] is False

def test_missing_category_mapping_fails():
    c = case(category="narrative", expected_facts=[], required_category_mappings={"physical risk": ["flood", "heat"]})
    assert grade(c=c)["category_mapping_pass"] is False

def test_valid_citations_do_not_rescue_incomplete_answer():
    result = grade(r=raw(claim="Revenue was discussed."))
    assert result["citation_pass"] is True and result["final_grade"] == "FAIL"

def test_correct_partial_answer_passes():
    c = case(category="narrative", expected_scope="partial", expected_years=[2023, 2022], expected_available_years=[2023],
             expected_facts=[], required_limitation_terms=["unavailable"],
             expected_unavailable_partitions=[{"ticker": "AAA", "fiscal_year": 2022}])
    r = raw(claim="AAA 2023 revenue was available; 2022 evidence was unavailable.", state_updates={
        "processed_query": {"intent": "financial_performance", "metadata": {"tickers": ["AAA"], "fiscal_years": [2023, 2022]}},
        "retrieval_partition_statuses": [{"ticker": "AAA", "fiscal_year": 2023, "candidate_count": 2}, {"ticker": "AAA", "fiscal_year": 2022, "candidate_count": 0}],
        "final_answer": {"answer_text": "AAA 2023 revenue was available; 2022 evidence was unavailable.", "grounding_status": "partially_grounded",
                         "insufficient_evidence": False, "claims": [], "citations": [{"citation_number": 1, "ticker": "AAA", "fiscal_year": 2023}]}})
    assert grade(c=c, r=r)["final_grade"] == "ACCEPTABLE_PARTIAL"

def test_unsupported_question():
    c = case(category="unsupported", expected_scope="unsupported", expected_tickers=[], expected_years=[], expected_facts=[], required_response_terms=["Form 10-K", "Form 8-K"])
    r = raw(state_updates={"status": "unsupported_scope", "final_answer": {"answer_text": "This system uses Form 10-K, not Form 8-K."}})
    assert grade(c=c, r=r)["final_grade"] == "CORRECTLY_UNSUPPORTED"

def test_missing_corpus_partition_without_partial_disclosure_fails():
    r = raw(state_updates={"retrieval_results": [], "retrieval_partition_statuses": [{"ticker": "AAA", "fiscal_year": 2023, "candidate_count": 0}]})
    assert grade(r=r)["router_coverage_pass"] is None and grade(r=r)["final_grade"] == "FAIL"

class HttpError(RuntimeError):
    def __init__(self, status_code):
        super().__init__(f"status code: {status_code}")
        self.status_code = status_code


def test_provider_rate_limit_classification_and_retry():
    attempts = 0
    def operation():
        nonlocal attempts
        attempts += 1
        if attempts < 3: raise HttpError(429)
        return "ok"
    value, count = execute_with_backoff(operation, max_attempts=3, base_delay_seconds=0, maximum_delay_seconds=0, sleep=lambda _: None, jitter=lambda _a, _b: 0)
    assert (value, count) == ("ok", 3)


def test_request_budget_error_is_not_retried():
    GroqRequestBudgetError = type("GroqRequestBudgetError", (RuntimeError,), {})
    with pytest.raises(RequestTooLargeError):
        execute_with_backoff(lambda: (_ for _ in ()).throw(GroqRequestBudgetError("estimated request exceeds configured budget")), sleep=lambda _: None)


def test_transient_exhaustion_does_not_retry_structural_gap():
    with pytest.raises(ProviderAttemptsExhaustedError) as caught:
        execute_with_backoff(lambda: (_ for _ in ()).throw(HttpError(503)), max_attempts=2, base_delay_seconds=0, maximum_delay_seconds=0, sleep=lambda _: None, jitter=lambda _a, _b: 0)
    assert caught.value.classification == "provider_transient"
    assert classify_provider_failure(ValueError("missing evidence structure")).classification == "agent_error"
