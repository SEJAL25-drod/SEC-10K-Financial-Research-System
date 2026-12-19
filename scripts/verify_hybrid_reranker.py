"""Verify the deterministic HybridReranker without FAISS or external APIs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Final

from pydantic import ValidationError

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reranking.reranker import HybridReranker
from schemas.chunk import FinancialChunk, NarrativeChunk, TableRowChunk
from schemas.chunk_metadata import ChunkMetadata
from schemas.common import Position, Provenance
from schemas.entity_scope import EntityScope
from schemas.enums import ChunkType, FilingType
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata
from schemas.retrieval_config import RetrievalConfig
from schemas.retrieval_result import RetrievalResult
from schemas.temporal_scope import TemporalScope


class VerificationError(AssertionError):
    """Raised when a hybrid-reranking invariant fails."""


def make_config(**updates: object) -> RetrievalConfig:
    """Create validated test configuration."""
    values: dict[str, object] = {
        "top_k": 20,
        "candidate_k": 50,
        "max_results": 10,
        "max_branches": 50,
        "score_threshold": -1.0,
    }
    values.update(updates)
    return RetrievalConfig(**values)


def make_query(
    intent: QueryIntent,
    text: str,
    *,
    tickers: tuple[str, ...] = (),
    years: tuple[int, ...] = (),
) -> ProcessedQuery:
    """Create one processed SEC 10-K query."""
    return ProcessedQuery(
        original_query=text,
        search_query=text,
        intent=intent,
        metadata=QueryMetadata(
            tickers=tickers,
            fiscal_years=years,
            temporal_scope=TemporalScope(),
            filing_type=FilingType.TEN_K,
            is_comparison=len(tickers) > 1,
            is_cross_entity_synthesis=False,
            entity_scope=EntityScope(),
        ),
    )


def make_result(
    index: int,
    *,
    ticker: str = "AAPL",
    year: int = 2023,
    score: float = 0.7,
    chunk_type: ChunkType = ChunkType.NARRATIVE,
    section_key: str = "business",
    section_name: str = "Business",
    title: str | None = "Evidence",
    content: str = "General business discussion.",
    chunk_id: str | None = None,
    embedding_id: str | None = None,
) -> RetrievalResult:
    """Create one schema-valid retrieval result."""
    resolved_chunk_id = chunk_id or f"chunk-{index}"
    resolved_embedding_id = embedding_id or f"embedding-{index}"
    metadata = ChunkMetadata(
        ticker=ticker,
        company_name=f"{ticker} Corporation",
        fiscal_year=year,
        filing_type=FilingType.TEN_K,
        chunk_type=chunk_type,
        parent_document=f"{ticker}-{year}-10-K",
        parent_id=None,
        section_key=section_key,
        section_name=section_name,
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
        word_count=max(1, len(content.split())),
        token_count=max(1, len(content.split())),
    )
    common = {
        "chunk_id": resolved_chunk_id,
        "title": title,
        "content": content,
        "metadata": metadata,
        "provenance": Provenance(
            source_file=f"{ticker}-{year}.json",
            page_number=None,
            section=section_name,
            subsection=None,
        ),
        "position": Position(start_index=None, end_index=None),
        "embedding_id": resolved_embedding_id,
        "embedding_model": "test-model",
        "score": None,
        "rerank_score": None,
    }
    if chunk_type == ChunkType.FINANCIAL:
        chunk = FinancialChunk(metric_name="revenue", **common)
    elif chunk_type == ChunkType.TABLE_ROW:
        chunk = TableRowChunk(row_index=0, **common)
    else:
        chunk = NarrativeChunk(**common)
    return RetrievalResult(
        chunk=chunk,
        embedding_id=resolved_embedding_id,
        score=score,
        distance=score,
        rank=index,
    )


def require(condition: bool, message: str) -> None:
    """Require a condition to be true."""
    if not condition:
        raise VerificationError(message)


def equal(actual: object, expected: object, name: str) -> None:
    """Require exact equality with a useful failure message."""
    if actual != expected:
        raise VerificationError(
            f"{name}: actual={actual!r}, expected={expected!r}."
        )


def run() -> None:
    """Run all required hybrid-reranker tests."""
    reranker = HybridReranker(make_config())
    tests: list[tuple[str, Callable[[], None]]] = []

    tests.append(("Empty input", lambda: equal(
        reranker.rerank(make_query(QueryIntent.UNKNOWN, "anything"), []),
        [],
        "empty output",
    )))

    def single() -> None:
        source = make_result(1)
        output = reranker.rerank(make_query(QueryIntent.GENERAL, "business"), [source])
        equal(len(output), 1, "count")
        equal(output[0].rank, 1, "rank")
    tests.append(("Single candidate", single))

    def semantic() -> None:
        query = make_query(QueryIntent.UNKNOWN, "general")
        high = make_result(1, score=0.9, content="general")
        low = make_result(2, score=0.2, content="general")
        output = reranker.rerank(query, [low, high])
        equal(output[0].embedding_id, high.embedding_id, "semantic winner")
    tests.append(("Semantic relevance", semantic))

    def metadata() -> None:
        query = make_query(QueryIntent.UNKNOWN, "revenue", tickers=("AAPL",), years=(2023,))
        match = make_result(1, ticker="AAPL", year=2023, score=0.6)
        mismatch = make_result(2, ticker="MSFT", year=2022, score=0.6)
        output = reranker.rerank(query, [mismatch, match])
        equal(output[0].embedding_id, match.embedding_id, "metadata winner")
    tests.append(("Metadata alignment", metadata))

    def financial_intent() -> None:
        query = make_query(QueryIntent.FINANCIAL_PERFORMANCE, "revenue earnings margin")
        direct = make_result(1, score=0.65, chunk_type=ChunkType.FINANCIAL, section_key="financial_statements", section_name="Financial Statements", content="Revenue earnings and profit margin increased.")
        unrelated = make_result(2, score=0.70, content="Office locations and general background.")
        equal(reranker.rerank(query, [unrelated, direct])[0].embedding_id, direct.embedding_id, "financial evidence")
    tests.append(("Financial-performance intent", financial_intent))

    def risk_intent() -> None:
        query = make_query(QueryIntent.RISK, "major business risks")
        risk = make_result(1, score=0.62, section_key="risk_factors", section_name="Risk Factors", content="Material business risk and uncertainty exposure.")
        financial = make_result(2, score=0.68, chunk_type=ChunkType.FINANCIAL, section_key="financial_statements", section_name="Financial Statements", content="Revenue table.")
        equal(reranker.rerank(query, [financial, risk])[0].embedding_id, risk.embedding_id, "risk evidence")
    tests.append(("Risk intent", risk_intent))

    def revenue_intent() -> None:
        query = make_query(QueryIntent.REVENUE_AND_GROWTH, "revenue growth drivers")
        revenue = make_result(1, score=0.60, chunk_type=ChunkType.TABLE_ROW, section_key="financial_statements", section_name="Financial Statements", content="Revenue growth was driven by customer demand and sales.")
        other = make_result(2, score=0.67, content="Employee office policies.")
        equal(reranker.rerank(query, [other, revenue])[0].embedding_id, revenue.embedding_id, "revenue evidence")
    tests.append(("Revenue intent", revenue_intent))

    def technology_intent() -> None:
        query = make_query(QueryIntent.AI_AND_TECHNOLOGY, "artificial intelligence automation strategy")
        tech = make_result(1, score=0.62, content="Artificial intelligence, machine learning, automation and technology strategy.")
        table = make_result(2, score=0.69, chunk_type=ChunkType.TABLE_ROW, section_key="financial_statements", section_name="Financial Statements", content="Cash balance table.")
        equal(reranker.rerank(query, [table, tech])[0].embedding_id, tech.embedding_id, "technology evidence")
    tests.append(("AI and technology intent", technology_intent))

    def chunk_type_not_absolute() -> None:
        query = make_query(QueryIntent.REVENUE_AND_GROWTH, "revenue")
        relevant_narrative = make_result(1, score=0.95, content="Revenue growth and sales demand.")
        weak_table = make_result(2, score=-0.5, chunk_type=ChunkType.TABLE_ROW, content="Headcount by office.")
        equal(reranker.rerank(query, [weak_table, relevant_narrative])[0].embedding_id, relevant_narrative.embedding_id, "chunk type domination")
    tests.append(("Chunk type is not universal", chunk_type_not_absolute))

    def lexical() -> None:
        query = make_query(QueryIntent.UNKNOWN, "research development spending trends")
        match = make_result(1, score=0.5, content="Research and development spending trends increased.")
        miss = make_result(2, score=0.5, content="Property lease locations.")
        equal(reranker.rerank(query, [miss, match])[0].embedding_id, match.embedding_id, "lexical winner")
    tests.append(("Lexical relevance", lexical))

    def multi_company() -> None:
        query = make_query(QueryIntent.REVENUE_AND_GROWTH, "Compare AAPL and MSFT revenue", tickers=("AAPL", "MSFT"))
        output = reranker.rerank(query, [make_result(1, ticker="AAPL"), make_result(2, ticker="MSFT")])
        equal({item.chunk.metadata.ticker for item in output}, {"AAPL", "MSFT"}, "companies")
    tests.append(("Multi-company comparison", multi_company))

    def multi_year() -> None:
        query = make_query(QueryIntent.FINANCIAL_PERFORMANCE, "revenue 2021 2022 2023", years=(2021, 2022, 2023))
        output = reranker.rerank(query, [make_result(1, year=2021), make_result(2, year=2022), make_result(3, year=2023), make_result(4, year=2020)])
        require(all(item.chunk.metadata.fiscal_year in {2021, 2022, 2023, 2020} for item in output), "Unexpected year mutation.")
        require(output[-1].chunk.metadata.fiscal_year == 2020, "Unrequested year was not penalized.")
    tests.append(("Multi-year alignment", multi_year))

    def duplicates() -> None:
        base = make_result(1, score=0.7, chunk_id="same-chunk")
        better_chunk = make_result(2, score=0.8, chunk_id="same-chunk")
        same_embedding = make_result(3, score=0.75, embedding_id=better_chunk.embedding_id)
        output = reranker.rerank(make_query(QueryIntent.UNKNOWN, "general"), [base, better_chunk, same_embedding])
        equal(len({item.chunk.chunk_id for item in output}), len(output), "chunk uniqueness")
        equal(len({item.embedding_id for item in output}), len(output), "embedding uniqueness")
    tests.append(("Duplicate chunk and embedding", duplicates))

    def deterministic() -> None:
        query = make_query(QueryIntent.UNKNOWN, "general")
        values = [make_result(2, score=0.5), make_result(1, score=0.5)]
        first = reranker.rerank(query, values)
        second = reranker.rerank(query, values)
        equal([item.embedding_id for item in first], [item.embedding_id for item in second], "ordering")
    tests.append(("Deterministic ordering", deterministic))

    def preserve_score() -> None:
        source = make_result(1, score=0.73)
        output = reranker.rerank(make_query(QueryIntent.UNKNOWN, "general"), [source])
        equal(output[0].score, 0.73, "semantic score")
        require(output[0].chunk.rerank_score is not None, "rerank_score is missing")
        equal(source.chunk.rerank_score, None, "source mutation")
    tests.append(("Semantic score preserved and rerank score populated", preserve_score))

    def ranks() -> None:
        output = reranker.rerank(make_query(QueryIntent.UNKNOWN, "general"), [make_result(3), make_result(1), make_result(2)])
        equal([item.rank for item in output], [1, 2, 3], "ranks")
    tests.append(("Rank rebuilding", ranks))

    def optional_fields() -> None:
        value = make_result(1, title=None, content="", section_key="business", section_name="Business")
        output = reranker.rerank(make_query(QueryIntent.GENERAL, "anything"), [value])
        equal(len(output), 1, "optional metadata output")
    tests.append(("Missing optional fields and empty content", optional_fields))

    def unknown() -> None:
        output = reranker.rerank(make_query(QueryIntent.UNKNOWN, "ambiguous question"), [make_result(1), make_result(2)])
        equal(len(output), 2, "unknown intent output")
    tests.append(("Unknown intent", unknown))

    def invalid_config() -> None:
        try:
            RetrievalConfig(semantic_weight=-0.1)
        except ValidationError:
            pass
        else:
            raise VerificationError("Negative weight was accepted.")
        try:
            RetrievalConfig(
                semantic_weight=0,
                metadata_weight=0,
                intent_weight=0,
                financial_weight=0,
                lexical_weight=0,
            )
        except ValidationError:
            return
        raise VerificationError("All-zero weights were accepted.")
    tests.append(("Configuration validation", invalid_config))

    for name, test in tests:
        try:
            test()
        except Exception as exc:
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            raise
        print(f"[PASS] {name}")


def main() -> int:
    """Run verification and return an operating-system exit code."""
    try:
        run()
    except Exception:
        print("HYBRID RERANKER VERIFICATION FAILED")
        return 1
    print("HYBRID RERANKER VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
