"""Regression tests for latest-filing and revenue-driver discovery coverage.

Run from the project root:
    python -m unittest scripts.test_latest_filing_discovery_quality -v
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from query.company_registry import CompanyRegistry
from utils.requirement_coverage import (
    is_revenue_driver_evidence,
    is_revenue_driver_query,
    revenue_driver_score,
    requests_latest_filing,
)
from validation.requirement_completeness_validator import RequirementCompletenessValidator


class LatestFilingDiscoveryQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.metadata_path = Path(self.temp_dir.name) / "embedding_metadata.json"
        self.metadata_path.write_text(
            json.dumps([
                {"ticker": "AAPL", "company_name": "Apple Inc.", "fiscal_year": 2024},
                {"ticker": "AAPL", "company_name": "Apple Inc.", "fiscal_year": 2025},
                {"ticker": "PFE", "company_name": "Pfizer Inc.", "fiscal_year": 2024},
                {"ticker": "PFE", "company_name": "Pfizer Inc.", "fiscal_year": 2025},
            ]),
            encoding="utf-8",
        )
        self.registry = CompanyRegistry.from_embedding_metadata(self.metadata_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_registry_derives_latest_year_per_ticker(self) -> None:
        self.assertEqual(
            self.registry.latest_fiscal_years,
            {"AAPL": 2025, "PFE": 2025},
        )

    def test_driver_query_requires_growth_or_causal_signal(self) -> None:
        query = SimpleNamespace(
            original_query=(
                "Compare key revenue growth drivers in the latest available 10-K filings "
                "across all indexed companies."
            ),
            search_query="key revenue growth drivers latest 10-K filings",
        )
        good = SimpleNamespace(
            title="MD&A Revenue Growth",
            content="Net sales increased due to higher unit sales and customer demand.",
        )
        weak = SimpleNamespace(
            title="Revenue Concentration",
            content="A small number of wholesalers account for a large share of revenue.",
        )
        self.assertTrue(is_revenue_driver_query(query))
        self.assertTrue(requests_latest_filing(query))
        self.assertEqual(revenue_driver_score(query, good), 1.0)
        self.assertTrue(is_revenue_driver_evidence(query, good))
        self.assertEqual(revenue_driver_score(query, weak), 0.0)
        self.assertFalse(is_revenue_driver_evidence(query, weak))

    def test_completeness_cells_are_per_company_and_latest_year(self) -> None:
        entity = SimpleNamespace(requirement_type="entity_discovery", description="all indexed companies")
        explanatory = SimpleNamespace(
            requirement_type="explanatory",
            requirement_id="revenue_drivers",
            description="Explain revenue growth drivers",
            metric_families=("revenue",),
            categories=(),
            operations=(),
        )
        query = SimpleNamespace(
            original_query="Compare revenue growth drivers in the latest available 10-K across all companies.",
            search_query="revenue growth drivers latest 10-K",
            metadata=SimpleNamespace(tickers=(), fiscal_years=()),
            requirements=SimpleNamespace(requirements=(entity, explanatory), unsupported_forms=()),
        )
        validator = RequirementCompletenessValidator(company_registry=self.registry)
        cells = validator._build_cells(query, query.requirements)
        discovery_cells = [cell for cell in cells if cell.requirement_type == "entity_discovery_explanatory"]
        self.assertEqual({cell.ticker for cell in discovery_cells}, {"AAPL", "PFE"})
        self.assertEqual({cell.year for cell in discovery_cells}, {2025})

    def test_completeness_rejects_old_or_irrelevant_filing_evidence(self) -> None:
        entity = SimpleNamespace(requirement_type="entity_discovery", description="all indexed companies")
        explanatory = SimpleNamespace(
            requirement_type="explanatory", requirement_id="revenue_drivers",
            description="Explain revenue growth drivers", metric_families=("revenue",),
            categories=(), operations=(),
        )
        query = SimpleNamespace(
            original_query="Compare revenue growth drivers in the latest available 10-K across all companies.",
            search_query="revenue growth drivers latest 10-K",
            metadata=SimpleNamespace(tickers=(), fiscal_years=()),
            requirements=SimpleNamespace(requirements=(entity, explanatory), unsupported_forms=()),
        )
        validator = RequirementCompletenessValidator(company_registry=self.registry)
        cell = next(c for c in validator._build_cells(query, query.requirements)
                    if c.ticker == "AAPL" and c.requirement_type == "entity_discovery_explanatory")
        latest_relevant = SimpleNamespace(
            chunk=SimpleNamespace(
                title="MD&A revenue drivers",
                content="Net sales increased due to higher iPhone unit sales.",
                metadata=SimpleNamespace(ticker="AAPL", fiscal_year=2025, metric_name="revenue", semantic_label=None),
            )
        )
        older_relevant = SimpleNamespace(
            chunk=SimpleNamespace(
                title="MD&A revenue drivers",
                content="Net sales increased due to higher iPhone unit sales.",
                metadata=SimpleNamespace(ticker="AAPL", fiscal_year=2024, metric_name="revenue", semantic_label=None),
            )
        )
        latest_irrelevant = SimpleNamespace(
            chunk=SimpleNamespace(
                title="Revenue concentration",
                content="A small number of wholesalers account for a large share of revenue.",
                metadata=SimpleNamespace(ticker="AAPL", fiscal_year=2025, metric_name="revenue", semantic_label=None),
            )
        )
        self.assertTrue(validator._evidence_supports(cell, (latest_relevant,), query=query))
        self.assertFalse(validator._evidence_supports(cell, (older_relevant,), query=query))
        self.assertFalse(validator._evidence_supports(cell, (latest_irrelevant,), query=query))

    def test_company_gap_requires_company_specific_disclosure(self) -> None:
        self.assertTrue(
            RequirementCompletenessValidator._limitation_disclosed_for_company(
                "PFE",
                "No relevant latest-filing revenue-driver evidence was available for Pfizer (PFE).",
            )
        )
        self.assertFalse(
            RequirementCompletenessValidator._limitation_disclosed_for_company(
                "PFE",
                "Some evidence was missing for a few companies.",
            )
        )


if __name__ == "__main__":
    unittest.main()
