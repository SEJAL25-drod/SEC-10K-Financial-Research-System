"""Dependency-light regression tests for the patched validator.

Run from any directory:
    python test_requirement_completeness_validator.py

The test injects a minimal stand-in for schemas.requirement_completeness so
these logic tests do not require the full application environment. The actual
project schema is NOT modified by this test.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from types import SimpleNamespace as NS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = PROJECT_ROOT / "validation" / "requirement_completeness_validator.py"

import schemas

schema_mod = types.ModuleType("schemas.requirement_completeness")

class CompletenessStatus(str, Enum):
    FULLY_GROUNDED_COMPLETE = "fully_grounded_complete"
    PARTIALLY_GROUNDED = "partially_grounded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INCOMPLETE_AVAILABLE_EVIDENCE = "incomplete_available_evidence"

class CompletenessIssueCode(str, Enum):
    CITATION_VALIDATION_FAILED = "citation_validation_failed"
    MISSING_EVIDENCE_DISCLOSURE = "missing_evidence_disclosure"
    INCORRECT_GROUNDING_STATUS = "incorrect_grounding_status"
    MISSING_FINANCIAL_METRIC = "missing_financial_metric"
    MISSING_CALCULATION_COMPONENT = "missing_calculation_component"
    MISSING_EXPLANATION = "missing_explanation"
    MISSING_COMPANY_CATEGORY_MAPPING = "missing_company_category_mapping"
    AVAILABLE_EVIDENCE_OMITTED = "available_evidence_omitted"

@dataclass
class RequirementCompletenessIssue:
    code: object
    message: str
    requirement_id: str | None = None
    requirement_type: str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    metric_family: str | None = None
    category: str | None = None
    supported_by_available_evidence: bool | None = None

@dataclass
class RequirementCompletenessResult:
    status: object
    is_complete: bool
    citation_grounded: bool
    applicable_requirement_ids: tuple
    evidence_supported_requirement_ids: tuple
    answer_covered_requirement_ids: tuple
    unsupported_requirement_ids: tuple
    omitted_available_requirement_ids: tuple
    errors: tuple
    warnings: tuple

schema_mod.CompletenessStatus = CompletenessStatus
schema_mod.CompletenessIssueCode = CompletenessIssueCode
schema_mod.RequirementCompletenessIssue = RequirementCompletenessIssue
schema_mod.RequirementCompletenessResult = RequirementCompletenessResult
sys.modules["schemas.requirement_completeness"] = schema_mod

spec = importlib.util.spec_from_file_location(
    "patched_validator", VALIDATOR_PATH
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
Validator = module.RequirementCompletenessValidator


def evidence(ticker, year, content, chunk_id="c1", metric_name="research_and_development"):
    chunk = NS(
        chunk_id=chunk_id,
        title="Financial information",
        content=content,
        metadata=NS(ticker=ticker, fiscal_year=year, metric_name=metric_name, semantic_label=""),
    )
    return NS(chunk_id=chunk_id, chunk=chunk)


def processed_query(tickers, years, reqs):
    return NS(
        original_query="Compare R&D spending across companies",
        metadata=NS(tickers=tuple(tickers), fiscal_years=tuple(years)),
        requirements=NS(requirements=tuple(reqs), unsupported_forms=()),
    )


def req(kind="numerical", metrics=("research_and_development",), operations=()):
    return NS(requirement_type=kind, metric_families=metrics, operations=operations,
              requirement_id="r1", description="research and development spending", categories=())


class ValidatorRegressionTests(unittest.TestCase):
    def setUp(self):
        self.validator = Validator()

    def test_multi_company_multi_year_numerical_scope_expands_panel(self):
        query = processed_query(("AAPL", "MSFT", "GOOGL"), (2022, 2023), [req()])
        cells = self.validator._build_cells(query, query.requirements)
        self.assertEqual(len(cells), 6)
        self.assertEqual({c.ticker for c in cells}, {"AAPL", "MSFT", "GOOGL"})
        self.assertEqual({c.year for c in cells}, {2022, 2023})

    def test_empty_requirements_do_not_become_insufficient_evidence(self):
        query = processed_query(("AAPL",), (), [])
        answer = NS(answer_text="Apple faces regulatory and supply-chain risks.",
                    claims=(), citations=(), insufficient_evidence=False,
                    grounding_status="grounded")
        result = self.validator.validate(
            processed_query=query,
            validated_evidence=NS(valid_evidence_items=()),
            generated_answer=answer,
            citation_validation=NS(is_valid=True),
        )
        self.assertTrue(result.is_complete)
        self.assertEqual(result.status, CompletenessStatus.FULLY_GROUNDED_COMPLETE)

    def test_numerical_requirement_needs_numeric_value_in_claim(self):
        query = processed_query(("AAPL",), (2023,), [req()])
        item = evidence("AAPL", 2023, "Research and development expense was 29,915 million.")
        answer = NS(
            answer_text="Apple's research and development spending increased.",
            claims=(NS(text="Apple's research and development spending increased.", citation_numbers=(1,)),),
            citations=(NS(citation_number=1, chunk_id="c1"),),
            insufficient_evidence=False, grounding_status="grounded",
        )
        result = self.validator.validate(
            processed_query=query,
            validated_evidence=NS(valid_evidence_items=(item,)),
            generated_answer=answer,
            citation_validation=NS(is_valid=True),
        )
        self.assertEqual(result.answer_covered_requirement_ids, ())
        self.assertTrue(result.omitted_available_requirement_ids)

    def test_claim_cannot_borrow_an_unrelated_valid_citation(self):
        query = processed_query(("AAPL",), (2023,), [req()])
        relevant = evidence("AAPL", 2023, "Research and development expense was 29,915 million.", "rd")
        unrelated = evidence("MSFT", 2023, "Cloud revenue was 100 million.", "cloud", "revenue")
        answer = NS(
            answer_text="Apple research and development expense was 29,915 million.",
            claims=(NS(text="Apple research and development expense was 29,915 million.", citation_numbers=(2,)),),
            citations=(NS(citation_number=1, chunk_id="rd"), NS(citation_number=2, chunk_id="cloud")),
            insufficient_evidence=False, grounding_status="grounded",
        )
        result = self.validator.validate(
            processed_query=query,
            validated_evidence=NS(valid_evidence_items=(relevant, unrelated)),
            generated_answer=answer,
            citation_validation=NS(is_valid=True),
        )
        self.assertEqual(result.answer_covered_requirement_ids, ())

    def test_claim_linked_to_relevant_chunk_covers_numeric_requirement(self):
        query = processed_query(("AAPL",), (2023,), [req()])
        item = evidence("AAPL", 2023, "Research and development expense was 29,915 million.", "rd")
        answer = NS(
            answer_text="Apple research and development expense was 29,915 million in FY2023.",
            claims=(NS(text="Apple research and development expense was 29,915 million in FY2023.", citation_numbers=(1,)),),
            citations=(NS(citation_number=1, chunk_id="rd"),),
            insufficient_evidence=False, grounding_status="grounded",
        )
        result = self.validator.validate(
            processed_query=query,
            validated_evidence=NS(valid_evidence_items=(item,)),
            generated_answer=answer,
            citation_validation=NS(is_valid=True),
        )
        self.assertEqual(result.evidence_supported_requirement_ids, result.answer_covered_requirement_ids)
        self.assertTrue(result.is_complete)

if __name__ == "__main__":
    unittest.main(verbosity=2)
