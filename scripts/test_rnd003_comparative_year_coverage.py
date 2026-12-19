"""Regression tests for comparative-year evidence coverage in RND-003."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from utils.evidence_coverage import evidence_coverage_years


class ComparativeYearCoverageTests(unittest.TestCase):
    def _chunk(self, *, chunk_type: str, content: str, filing_year: int = 2023):
        metadata = SimpleNamespace(
            fiscal_year=filing_year,
            chunk_type=chunk_type,
        )
        return SimpleNamespace(metadata=metadata, content=content)

    def test_table_header_exposes_comparative_years_without_rewriting_filing_year(self):
        chunk = self._chunk(
            chunk_type="TABLE",
            content="Research and development | 2023 | 2022 | 2021\n27.195 | 24.512 | 20.716",
        )
        self.assertEqual(evidence_coverage_years(chunk), frozenset({2021, 2022, 2023}))
        self.assertEqual(chunk.metadata.fiscal_year, 2023)

    def test_financial_header_label_exposes_comparative_years(self):
        chunk = self._chunk(
            chunk_type="FINANCIAL",
            content="Years: 2023, 2022, 2021\nResearch and development: 27.195, 24.512, 20.716",
        )
        self.assertEqual(evidence_coverage_years(chunk), frozenset({2021, 2022, 2023}))

    def test_arbitrary_narrative_year_mentions_do_not_expand_coverage(self):
        chunk = self._chunk(
            chunk_type="FINANCIAL",
            content="The company was founded in 1975 and reported research costs in 2021.",
        )
        self.assertEqual(evidence_coverage_years(chunk), frozenset({2023}))


if __name__ == "__main__":
    unittest.main()
