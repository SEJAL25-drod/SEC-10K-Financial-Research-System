"""Regression tests for requirement coverage and repair-cell construction.

Run from the project root with:
    python -m unittest scripts.test_requirement_coverage_v2 -v
"""
from types import SimpleNamespace
import unittest

from schemas.evidence_requirements import Requirement, RequirementType
from utils.requirement_coverage import (
    required_coverage_keys,
    evaluate_requirement_coverage,
)


class RequirementCoverageV2Tests(unittest.TestCase):
    def setUp(self):
        self.query = SimpleNamespace(
            metadata=SimpleNamespace(tickers=("AAPL",), fiscal_years=(2023,)),
            requirements=SimpleNamespace(requirements=(
                Requirement(
                    requirement_type=RequirementType.EXPLANATORY,
                    metric_families=("revenue",),
                ),
                Requirement(
                    requirement_type=RequirementType.EXPLANATORY,
                    description="major business segments",
                    categories=("business_segments",),
                ),
            )),
        )

    def _chunk(self, content, chunk_type="NARRATIVE"):
        return SimpleNamespace(
            title="",
            content=content,
            metadata=SimpleNamespace(
                ticker="AAPL",
                fiscal_year=2023,
                chunk_type=chunk_type,
            ),
        )

    def test_distinct_explanatory_needs_do_not_collapse(self):
        keys = required_coverage_keys(self.query)
        self.assertIn(("explanatory", "AAPL", 2023, "metric:revenue"), keys)
        self.assertIn(("explanatory", "AAPL", 2023, "business_segments"), keys)
        self.assertEqual(len(keys), 2)

    def test_generic_narrative_does_not_satisfy_segment_need(self):
        coverage = evaluate_requirement_coverage(
            self.query,
            self._chunk("Apple discussed its services strategy and customer experience."),
        )
        self.assertNotIn(
            ("explanatory", "AAPL", 2023, "business_segments"),
            coverage.supported,
        )

    def test_segment_narrative_satisfies_segment_candidate(self):
        coverage = evaluate_requirement_coverage(
            self.query,
            self._chunk("Apple reports its geographic segments, including Greater China and Europe."),
        )
        self.assertIn(
            ("explanatory", "AAPL", 2023, "business_segments"),
            coverage.supported,
        )

    def test_segment_table_can_contribute_candidate_coverage(self):
        coverage = evaluate_requirement_coverage(
            self.query,
            self._chunk("Family of Apps and Reality Labs segment revenue.", "TABLE_OVERVIEW"),
        )
        self.assertIn(
            ("explanatory", "AAPL", 2023, "business_segments"),
            coverage.supported,
        )


if __name__ == "__main__":
    unittest.main()
