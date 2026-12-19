"""Regression tests for the production completeness schema and RND-003 failure.

Run from the project root:
    python -m unittest scripts.test_requirement_completeness_schema -v
"""
from types import SimpleNamespace as NS
import unittest

from schemas.requirement_completeness import (
    CompletenessStatus,
    RequirementCompletenessResult,
)
from validation.requirement_completeness_validator import RequirementCompletenessValidator


class RequirementCompletenessSchemaTests(unittest.TestCase):
    def test_partially_grounded_result_can_have_warnings_without_errors(self):
        result = RequirementCompletenessResult(
            status=CompletenessStatus.PARTIALLY_GROUNDED,
            is_complete=False,
            citation_grounded=True,
            applicable_requirement_ids=("r1:AAPL:2023:revenue", "r1:AAPL:2023:net_income"),
            evidence_supported_requirement_ids=("r1:AAPL:2023:revenue",),
            answer_covered_requirement_ids=("r1:AAPL:2023:revenue",),
            unsupported_requirement_ids=("r1:AAPL:2023:net_income",),
            omitted_available_requirement_ids=(),
            errors=(),
            warnings=(),
        )
        self.assertFalse(result.is_complete)
        self.assertEqual(result.status, CompletenessStatus.PARTIALLY_GROUNDED)

    def test_fully_grounded_result_is_complete(self):
        result = RequirementCompletenessResult(
            status=CompletenessStatus.FULLY_GROUNDED_COMPLETE,
            is_complete=True,
            citation_grounded=True,
            applicable_requirement_ids=("r1:AAPL:2023:revenue",),
            evidence_supported_requirement_ids=("r1:AAPL:2023:revenue",),
            answer_covered_requirement_ids=("r1:AAPL:2023:revenue",),
            unsupported_requirement_ids=(),
            omitted_available_requirement_ids=(),
            errors=(),
            warnings=(),
        )
        self.assertTrue(result.is_complete)

    def test_partial_status_cannot_be_marked_complete(self):
        with self.assertRaises(ValueError):
            RequirementCompletenessResult(
                status=CompletenessStatus.PARTIALLY_GROUNDED,
                is_complete=True,
                citation_grounded=True,
                applicable_requirement_ids=("r1",),
                evidence_supported_requirement_ids=("r1",),
                answer_covered_requirement_ids=("r1",),
                unsupported_requirement_ids=(),
                omitted_available_requirement_ids=(),
                errors=(),
                warnings=(),
            )

    def test_validator_rnd003_partial_result_no_longer_raises_schema_error(self):
        query = NS(
            original_query="What happened to Apple's revenue and net income in FY2023?",
            metadata=NS(tickers=("AAPL",), fiscal_years=(2023,)),
            requirements=NS(requirements=(NS(
                requirement_id="r1",
                requirement_type="numerical",
                metric_families=("revenue", "net_income"),
                operations=(),
                categories=(),
                description="revenue and net income",
            ),), unsupported_forms=()),
        )
        chunk = NS(
            chunk_id="rev2023",
            title="Income statement",
            content="Net sales revenue was 383285 million.",
            metadata=NS(
                ticker="AAPL",
                fiscal_year=2023,
                metric_name="revenue",
                semantic_label="",
            ),
        )
        evidence_item = NS(chunk_id="rev2023", chunk=chunk)
        answer = NS(
            answer_text=(
                "Apple revenue in FY2023 was 383,285 million. "
                "Net income details are not available in selected evidence."
            ),
            claims=(NS(
                text="Apple revenue in FY2023 was 383,285 million.",
                citation_numbers=(1,),
            ),),
            citations=(NS(citation_number=1, chunk_id="rev2023"),),
            insufficient_evidence=False,
            grounding_status="partially_grounded",
        )

        result = RequirementCompletenessValidator().validate(
            processed_query=query,
            validated_evidence=NS(valid_evidence_items=(evidence_item,)),
            generated_answer=answer,
            citation_validation=NS(is_valid=True),
        )

        self.assertEqual(result.status, CompletenessStatus.PARTIALLY_GROUNDED)
        self.assertFalse(result.is_complete)
        self.assertEqual(result.errors, ())
        self.assertIn("r1:AAPL:2023:net_income", result.unsupported_requirement_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
