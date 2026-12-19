"""Verify RetrievalRouter with deterministic in-memory test doubles."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.retrieval_router import (
    RetrievalRouter,
    RetrievalRouterError,
    RetrievalRouterValidationError,
)
from schemas.chunk import NarrativeChunk
from schemas.chunk_metadata import ChunkMetadata
from schemas.common import Position, Provenance
from schemas.entity_scope import EntityScope
from schemas.enums import ChunkType, FilingType
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata
from schemas.retrieval_config import RetrievalConfig
from schemas.retrieval_result import RetrievalResult
from schemas.temporal_scope import TemporalScope, TemporalScopeType


class VerificationError(AssertionError):
    """Raised when a router verification invariant fails."""


class FakeRetriever:
    """Return a controlled candidate pool and record retrieval calls."""

    def __init__(
        self,
        results: list[RetrievalResult],
        *,
        fail: bool = False,
    ) -> None:
        self.results = results
        self.fail = fail
        self.calls: list[tuple[str, int | None, int | None]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_results: int | None = None,
    ) -> list[RetrievalResult]:
        self.calls.append((query, top_k, max_results))
        if self.fail:
            raise RuntimeError("simulated retrieval failure")
        limit = len(self.results) if max_results is None else max_results
        return self.results[:limit]


class FakeMetadataFilter:
    """Apply the real MetadataFilter field semantics in memory."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[object] = []

    def filter(self, results: list[RetrievalResult], metadata_filter: object) -> list[RetrievalResult]:
        self.calls.append(metadata_filter)
        if self.fail:
            raise RuntimeError("simulated metadata-filter failure")
        if metadata_filter is None:
            return results
        return [
            result
            for result in results
            if (
                (metadata_filter.ticker is None or result.chunk.metadata.ticker == metadata_filter.ticker)
                and (
                    metadata_filter.fiscal_year is None
                    or result.chunk.metadata.fiscal_year == metadata_filter.fiscal_year
                )
            )
        ]


def make_result(
    ticker: str,
    year: int,
    score: float,
    index: int,
    *,
    chunk_id: str | None = None,
    embedding_id: str | None = None,
) -> RetrievalResult:
    """Create one valid deterministic retrieval result."""
    resolved_chunk_id = chunk_id or f"chunk-{ticker}-{year}-{index}"
    resolved_embedding_id = embedding_id or f"embedding-{ticker}-{year}-{index}"
    chunk = NarrativeChunk(
        chunk_id=resolved_chunk_id,
        title=f"{ticker} {year}",
        content=f"Evidence for {ticker} fiscal year {year}.",
        metadata=ChunkMetadata(
            ticker=ticker,
            company_name=f"{ticker} Corporation",
            fiscal_year=year,
            filing_type=FilingType.TEN_K,
            chunk_type=ChunkType.NARRATIVE,
            parent_document=ticker,
            parent_id=None,
            section_key="business",
            section_name="Business",
            subsection=None,
            page_number=None,
            source_type="test",
            source_file=f"{ticker}-{year}.json",
            table_type=None,
            table_subtype=None,
            semantic_label=None,
            row_index=None,
            statement_type=None,
            metric_name=None,
            word_count=6,
            token_count=7,
        ),
        provenance=Provenance(
            source_file=f"{ticker}-{year}.json",
            page_number=1,
            section="Business",
            subsection=None,
        ),
        position=Position(start_index=0, end_index=20),
        embedding_id=resolved_embedding_id,
        embedding_model="test-model",
        score=None,
        rerank_score=None,
    )
    return RetrievalResult(
        chunk=chunk,
        embedding_id=resolved_embedding_id,
        score=score,
        distance=score,
        rank=index,
    )


def make_query(
    *,
    query: str = "revenue",
    tickers: tuple[str, ...] = (),
    years: tuple[int, ...] = (),
    temporal_scope: TemporalScope | None = None,
    comparison: bool = False,
    filing_type: FilingType = FilingType.TEN_K,
) -> ProcessedQuery:
    """Create one valid ProcessedQuery for router verification."""
    return ProcessedQuery(
        original_query=query,
        search_query=query,
        intent=QueryIntent.UNKNOWN,
        metadata=QueryMetadata(
            tickers=tickers,
            fiscal_years=years,
            temporal_scope=temporal_scope or TemporalScope(),
            filing_type=filing_type,
            is_comparison=comparison,
            is_cross_entity_synthesis=False,
            entity_scope=EntityScope(),
        ),
    )


def config(**updates: object) -> RetrievalConfig:
    """Create router configuration with test-friendly defaults."""
    values: dict[str, object] = {
        "top_k": 10,
        "candidate_k": 20,
        "max_results": 10,
        "max_branches": 50,
        "score_threshold": -1.0,
    }
    values.update(updates)
    return RetrievalConfig(**values)


def require(condition: bool, message: str) -> None:
    """Raise VerificationError when an invariant fails."""
    if not condition:
        raise VerificationError(message)


def route(
    query: ProcessedQuery,
    results: list[RetrievalResult],
    *,
    retrieval_config: RetrievalConfig | None = None,
) -> tuple[list[RetrievalResult], FakeRetriever, FakeMetadataFilter]:
    """Route one query using controlled test doubles."""
    retriever = FakeRetriever(results)
    metadata_filter = FakeMetadataFilter()
    router = RetrievalRouter(
        retriever,
        metadata_filter,
        retrieval_config or config(),
    )
    return router.route(query), retriever, metadata_filter


def run_tests() -> None:
    """Execute all required retrieval-router tests."""
    pool = [
        make_result("AAPL", 2020, 0.99, 1),
        make_result("AAPL", 2021, 0.98, 2),
        make_result("AAPL", 2022, 0.97, 3),
        make_result("AAPL", 2023, 0.96, 4),
        make_result("AAPL", 2024, 0.95, 5),
        make_result("MSFT", 2020, 0.84, 6),
        make_result("MSFT", 2021, 0.83, 7),
        make_result("MSFT", 2022, 0.82, 8),
        make_result("MSFT", 2023, 0.81, 9),
        make_result("MSFT", 2024, 0.80, 10),
    ]

    actual, retriever, filters = route(
        make_query(tickers=("AAPL",), years=(2023,)),
        pool,
    )
    require(len(retriever.calls) == 1, "Single-company query must create one branch.")
    require(all(r.chunk.metadata.ticker == "AAPL" and r.chunk.metadata.fiscal_year == 2023 for r in actual), "Single branch filtering failed.")
    print("[PASS] Single company branch")

    actual, retriever, _ = route(
        make_query(tickers=("AAPL", "MSFT"), years=(2023,), comparison=True),
        pool,
    )
    require(len(retriever.calls) == 2, "Multi-company query must create two branches.")
    require({r.chunk.metadata.ticker for r in actual} == {"AAPL", "MSFT"}, "Both companies must survive.")
    print("[PASS] Multiple company branches and fairness")

    _, retriever, _ = route(make_query(tickers=("AAPL",), years=(2021, 2022, 2023)), pool)
    require(len(retriever.calls) == 3, "Multiple years must create three branches.")
    print("[PASS] Multiple year branches")

    range_scope = TemporalScope(scope_type=TemporalScopeType.RANGE, start_year=2020, end_year=2024)
    _, retriever, _ = route(make_query(tickers=("AAPL",), temporal_scope=range_scope), pool)
    require(len(retriever.calls) == 5, "Range must create five branches.")
    print("[PASS] Year range branches")

    _, retriever, _ = route(make_query(tickers=("AAPL", "MSFT"), temporal_scope=range_scope), pool)
    require(len(retriever.calls) == 10, "Ticker/year product must create ten branches.")
    print("[PASS] Multi-company multi-year Cartesian product")

    industry_query = make_query(query="Revenue drivers across technology companies")
    _, retriever, filters = route(industry_query, pool)
    require(len(retriever.calls) == 1, "Industry query must use one semantic branch.")
    require(filters.calls == [None], "Industry query must not invent metadata filters.")
    print("[PASS] Industry query without ticker hallucination")

    _, _, filters = route(make_query(query="general business strategy"), pool)
    require(filters.calls == [None], "Unconstrained query must remain semantic-only.")
    print("[PASS] No-constraint semantic retrieval")

    actual, _, _ = route(make_query(tickers=("AAPL",), years=(2023,)), pool)
    require(all(r.chunk.metadata.fiscal_year == 2023 for r in actual), "Irrelevant years survived.")
    print("[PASS] Metadata filtering removes irrelevant years")

    deep_pool = [make_result("AAPL", 2022, 0.99 - i / 100, i + 1) for i in range(5)]
    deep_pool.append(make_result("AAPL", 2023, 0.70, 6))
    actual, retriever, _ = route(
        make_query(tickers=("AAPL",), years=(2023,)),
        deep_pool,
        retrieval_config=config(top_k=3, candidate_k=10, max_results=3),
    )
    require(retriever.calls[0][1:] == (10, 10), "Router did not request candidate_k.")
    require(any(r.chunk.metadata.fiscal_year == 2023 for r in actual), "Deep relevant candidate was lost.")
    print("[PASS] Candidate depth preserves recall")

    duplicate_chunk = make_result("MSFT", 2023, 0.90, 11, chunk_id=pool[3].chunk.chunk_id)
    duplicate_embedding = make_result("MSFT", 2023, 0.89, 12, embedding_id=pool[3].embedding_id)
    actual, _, _ = route(make_query(tickers=("AAPL", "MSFT"), years=(2023,)), pool + [duplicate_chunk, duplicate_embedding])
    require(len({r.chunk.chunk_id for r in actual}) == len(actual), "Duplicate chunk survived.")
    require(len({r.embedding_id for r in actual}) == len(actual), "Duplicate embedding survived.")
    print("[PASS] Chunk and embedding deduplication")

    actual, _, _ = route(make_query(), [])
    require(actual == [], "Empty retrieval must return an empty list.")
    print("[PASS] Empty retrieval result")

    failing_retriever = FakeRetriever([], fail=True)
    try:
        RetrievalRouter(failing_retriever, FakeMetadataFilter(), config()).route(make_query())
    except RetrievalRouterError as exc:
        require(exc.__cause__ is not None, "Retriever failure cause was not preserved.")
    else:
        raise VerificationError("Retriever failure was not raised.")
    print("[PASS] Retriever failure propagation")

    try:
        RetrievalRouter(FakeRetriever(pool), FakeMetadataFilter(fail=True), config()).route(make_query())
    except RetrievalRouterError as exc:
        require(exc.__cause__ is not None, "Filter failure cause was not preserved.")
    else:
        raise VerificationError("Metadata-filter failure was not raised.")
    print("[PASS] Metadata-filter failure propagation")

    invalid = make_query().model_copy(update={"metadata": make_query().metadata.model_copy(update={"filing_type": FilingType.TEN_Q})})
    try:
        RetrievalRouter(FakeRetriever(pool), FakeMetadataFilter(), config()).route(invalid)
    except RetrievalRouterValidationError:
        pass
    else:
        raise VerificationError("Non-10-K query was accepted.")
    print("[PASS] 10-K enforcement")

    first, _, _ = route(make_query(tickers=("AAPL", "MSFT"), years=(2023,)), pool)
    second, _, _ = route(make_query(tickers=("AAPL", "MSFT"), years=(2023,)), pool)
    require([r.embedding_id for r in first] == [r.embedding_id for r in second], "Ordering is not deterministic.")
    require([r.rank for r in first] == list(range(1, len(first) + 1)), "Ranks are not consecutive.")
    print("[PASS] Deterministic ordering and rank rebuilding")

    try:
        route(
            make_query(tickers=("AAPL", "MSFT"), temporal_scope=range_scope),
            pool,
            retrieval_config=config(max_branches=5),
        )
    except RetrievalRouterValidationError:
        pass
    else:
        raise VerificationError("Branch budget was not enforced.")
    print("[PASS] Configured branch budget")


def main() -> int:
    """Run verification and return a process exit code."""
    try:
        run_tests()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("RETRIEVAL ROUTER VERIFICATION FAILED")
        return 1
    print("RETRIEVAL ROUTER VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
