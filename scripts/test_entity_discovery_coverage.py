"""Focused regression tests for 15-company entity-discovery coverage.

Run from the project root:
    python -m unittest scripts.test_entity_discovery_coverage -v
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from retrieval.retrieval_router import RetrievalRouter
from reranking.reranker import HybridReranker
from context.context_builder import ContextBuilder


def discovery_query():
    return SimpleNamespace(
        requirements=SimpleNamespace(requirements=[
            SimpleNamespace(requirement_type=SimpleNamespace(value="entity_discovery"))
        ]),
        metadata=SimpleNamespace(tickers=()),
    )


def profile(ticker, chunk_id, score, fiscal_year=2025):
    result = SimpleNamespace(
        chunk=SimpleNamespace(
            metadata=SimpleNamespace(ticker=ticker, fiscal_year=fiscal_year),
            chunk_id=chunk_id,
        ),
        embedding_id=f"emb-{chunk_id}",
        score=score,
        distance=1.0 - score,
    )
    return SimpleNamespace(result=result)


class RouterDiscoveryCoverageTests(unittest.TestCase):
    def test_router_reserves_one_candidate_per_registry_company(self):
        router = object.__new__(RetrievalRouter)
        router._company_registry = SimpleNamespace(tickers={"AAPL", "MSFT", "AMZN"})
        router._reservation_sort_key = lambda *, profile, processed_query: (
            profile.result.score,
        )
        profiles = [
            profile("AAPL", "a1", 0.80),
            profile("AAPL", "a2", 0.95),
            profile("MSFT", "m1", 0.70),
            profile("AMZN", "z1", 0.90),
        ]

        selected = router._reserve_discovery_company_evidence(
            profiles=profiles,
            processed_query=discovery_query(),
            router_limit=30,
        )

        tickers = {item.result.chunk.metadata.ticker for item in selected}
        self.assertEqual(tickers, {"AAPL", "MSFT", "AMZN"})
        self.assertEqual(len(selected), 3)
        self.assertEqual(
            next(item for item in selected if item.result.chunk.metadata.ticker == "AAPL").result.chunk.chunk_id,
            "a2",
        )


class RerankerDiscoveryCoverageTests(unittest.TestCase):
    def test_reranker_preserves_one_result_per_represented_company(self):
        reranker = object.__new__(HybridReranker)
        reranker._config = SimpleNamespace(max_results=2, top_k=30)
        scored = []
        for ticker, chunk_id in [("AAPL", "a1"), ("MSFT", "m1"), ("AMZN", "z1")]:
            item = SimpleNamespace(
                chunk=SimpleNamespace(
                    metadata=SimpleNamespace(ticker=ticker),
                    chunk_id=chunk_id,
                ),
                embedding_id=f"emb-{chunk_id}",
                score=0.9,
                distance=0.1,
            )
            scored.append((item, 0.9))

        # This test isolates company reservation. Year resolution is a
        # separate concern and requires a fully validated ProcessedQuery;
        # the lightweight fixture intentionally models only discovery fields.
        with patch("reranking.reranker.resolve_requested_years", return_value=()):
            selected = reranker._select_with_coverage(
                processed_query=discovery_query(),
                scored=scored,
            )

        self.assertEqual(
            {item[0].chunk.metadata.ticker for item in selected},
            {"AAPL", "MSFT", "AMZN"},
        )


    def test_entity_discovery_output_is_sorted_by_rerank_score(self):
        reranker = object.__new__(HybridReranker)
        reranker._config = SimpleNamespace(max_results=2, top_k=30)
        reranker._company_registry = SimpleNamespace(
            tickers={"AAPL", "MSFT", "AMZN"},
            latest_fiscal_years={},
        )
        scored = [
            (profile("AAPL", "a1", 0.30).result, 0.30),
            (profile("MSFT", "m1", 0.95).result, 0.95),
            (profile("AMZN", "z1", 0.60).result, 0.60),
        ]
        reranker._coverage_relevance = lambda query, result: 1.0

        with patch("reranking.reranker.resolve_requested_years", return_value=()):
            selected = reranker._select_with_coverage(
                processed_query=discovery_query(),
                scored=scored,
            )

        scores = [score for _, score in selected]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len({item.chunk.metadata.ticker for item, _ in selected}), 3)

    def test_latest_discovery_never_substitutes_older_filing(self):
        reranker = object.__new__(HybridReranker)
        reranker._config = SimpleNamespace(max_results=2, top_k=30)
        reranker._company_registry = SimpleNamespace(
            tickers={"AAPL", "MSFT"},
            latest_fiscal_years={"AAPL": 2025, "MSFT": 2026},
        )
        query = discovery_query()
        query.original_query = "Analyze the latest available annual filings"
        query.search_query = query.original_query

        scored = [
            (profile("AAPL", "a-old", 0.99, 2024).result, 0.99),
            (profile("MSFT", "m-latest", 0.50, 2026).result, 0.50),
        ]
        reranker._coverage_relevance = lambda query, result: 1.0

        with patch("reranking.reranker.resolve_requested_years", return_value=()):
            selected = reranker._select_with_coverage(
                processed_query=query,
                scored=scored,
            )

        selected_tickers = {item.chunk.metadata.ticker for item, _ in selected}
        self.assertEqual(selected_tickers, {"MSFT"})
        self.assertEqual(selected[0][0].chunk.metadata.fiscal_year, 2026)


class RouterLatestFilingBranchTests(unittest.TestCase):
    def test_latest_discovery_creates_company_specific_year_filters(self):
        router = object.__new__(RetrievalRouter)
        router._company_registry = SimpleNamespace(
            tickers={"AAPL", "MSFT", "NVDA"},
            latest_fiscal_years={"AAPL": 2025, "MSFT": 2026, "NVDA": 2026},
        )
        router._config = SimpleNamespace(max_branches=50)
        query = discovery_query()
        query.original_query = "Analyze the latest available annual filings"
        query.search_query = query.original_query

        # _create_branches only needs the requested-year resolver to return
        # explicit years. This fixture is testing registry-driven latest-year
        # branches, so bypass ProcessedQuery validation in that unrelated path.
        with (
            patch.object(RetrievalRouter, "_resolve_years", return_value=()),
            patch.object(RetrievalRouter, "_build_branch_query", return_value="latest filing"),
        ):
            branches = router._create_branches(query)

        self.assertEqual(
            {(branch.ticker, branch.fiscal_year) for branch in branches},
            {("AAPL", 2025), ("MSFT", 2026), ("NVDA", 2026)},
        )


class ContextDiscoveryBudgetTests(unittest.TestCase):
    def test_context_assigns_compact_budget_for_all_15_companies(self):
        builder = object.__new__(ContextBuilder)
        builder._config = SimpleNamespace(
            max_item_characters=5000,
            max_context_tokens=3500,
            max_context_characters=14000,
        )

        per_company_limit = builder._discovery_item_char_limit(15)

        self.assertGreater(per_company_limit, 0)
        self.assertLessEqual(per_company_limit * 15, 14000)
        self.assertLessEqual((per_company_limit * 15 + 3) // 4, 3500)


if __name__ == "__main__":
    unittest.main()
