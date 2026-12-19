
from types import SimpleNamespace

import pytest

from generation.answer_generator import (
    AnswerGenerator,
    AnswerOutputValidationError,
)


def test_explicit_all_companies_query_uses_batches():
    query = SimpleNamespace(
        original_query="Analyze latest filings of all 15 indexed companies"
    )
    assert AnswerGenerator._should_use_batched_discovery(query)


def test_single_company_query_does_not_use_batches():
    query = SimpleNamespace(
        original_query="Analyze Apple's revenue growth drivers"
    )
    assert not AnswerGenerator._should_use_batched_discovery(query)


def test_batch_payload_requires_every_ticker_and_valid_ids():
    payload = {
        "company_summaries": [
            {
                "ticker": "AAPL",
                "evidence_status": "supported",
                "summary": "Supported summary",
                "findings": ["Driver"],
                "evidence_chunk_ids": ["A1"],
            },
            {
                "ticker": "AMZN",
                "evidence_status": "insufficient",
                "summary": "Insufficient evidence",
                "findings": [],
                "evidence_chunk_ids": [],
            },
        ]
    }

    AnswerGenerator._validate_company_batch_payload(
        payload,
        batch_tickers=["AAPL", "AMZN"],
        allowed_ids_by_ticker={
            "AAPL": {"A1"},
            "AMZN": {"A2"},
        },
    )


def test_batch_payload_rejects_foreign_evidence_id():
    payload = {
        "company_summaries": [
            {
                "ticker": "AAPL",
                "evidence_status": "supported",
                "summary": "Supported summary",
                "findings": ["Driver"],
                "evidence_chunk_ids": ["OTHER"],
            }
        ]
    }

    with pytest.raises(AnswerOutputValidationError):
        AnswerGenerator._validate_company_batch_payload(
            payload,
            batch_tickers=["AAPL"],
            allowed_ids_by_ticker={"AAPL": {"A1"}},
        )


def test_batch_payload_rejects_missing_company():
    with pytest.raises(AnswerOutputValidationError):
        AnswerGenerator._validate_company_batch_payload(
            {"company_summaries": []},
            batch_tickers=["AAPL"],
            allowed_ids_by_ticker={"AAPL": set()},
        )
