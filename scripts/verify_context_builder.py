"""Verify ContextBuilder without retrieval, embeddings, or external services."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from context.context_builder import ContextBuilder
from schemas.chunk import (
    CrossReferenceChunk,
    FinancialChunk,
    NarrativeChunk,
    TableRowChunk,
)
from schemas.chunk_metadata import ChunkMetadata
from schemas.common import Position, Provenance
from schemas.context_config import ContextConfig
from schemas.context_package import ContextPackage
from schemas.entity_scope import EntityScope, EntityScopeType
from schemas.enums import (
    ChunkType,
    FilingType,
    StatementType,
    TableType,
)
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata
from schemas.retrieval_result import RetrievalResult
from schemas.temporal_scope import TemporalScope, TemporalScopeType


class VerificationError(AssertionError):
    """Raised when a context-builder invariant fails."""


def require(condition: bool, message: str) -> None:
    """Raise VerificationError when an invariant is false."""
    if not condition:
        raise VerificationError(message)


def equal(actual: object, expected: object, name: str) -> None:
    """Require exact equality and report actual and expected values."""
    if actual != expected:
        raise VerificationError(
            f"{name} mismatch: actual={actual!r}, expected={expected!r}."
        )


def make_query(
    *,
    tickers: tuple[str, ...] = ("AAPL",),
    years: tuple[int, ...] = (2023,),
    comparison: bool = False,
) -> ProcessedQuery:
    """Create a valid controlled SEC 10-K ProcessedQuery."""
    entity_scope = EntityScope(
        scope_type=(
            EntityScopeType.MULTI_COMPANY
            if len(tickers) > 1
            else EntityScopeType.COMPANY
        ),
        entities=tickers,
    )
    temporal_scope = TemporalScope(
        scope_type=(
            TemporalScopeType.MULTIPLE_YEARS
            if len(years) > 1
            else TemporalScopeType.SPECIFIC_YEAR
        )
    )
    return ProcessedQuery(
        original_query="Compare SEC 10-K evidence",
        search_query="SEC 10-K evidence comparison",
        intent=QueryIntent.FINANCIAL_PERFORMANCE,
        metadata=QueryMetadata(
            tickers=tickers,
            fiscal_years=years,
            temporal_scope=temporal_scope,
            filing_type=FilingType.TEN_K,
            is_comparison=comparison,
            is_cross_entity_synthesis=comparison,
            entity_scope=entity_scope,
        ),
    )


def make_metadata(
    *,
    ticker: str,
    year: int,
    chunk_type: ChunkType,
    section_key: str = "financial_statements",
    section_name: str = "Financial Statements",
    page_number: int | None = 10,
    table_type: TableType | None = None,
    row_index: int | None = None,
    statement_type: StatementType | None = None,
    metric_name: str | None = None,
) -> ChunkMetadata:
    """Create valid metadata while preserving optional-field behavior."""
    return ChunkMetadata(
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
        page_number=page_number,
        source_type="sec_filing",
        source_file=f"{ticker}-{year}-10-k.json",
        table_type=table_type,
        table_subtype=None,
        semantic_label=None,
        row_index=row_index,
        statement_type=statement_type,
        metric_name=metric_name,
        word_count=8,
        token_count=10,
    )


def common_chunk_fields(
    *,
    index: int,
    ticker: str,
    year: int,
    content: str,
    metadata: ChunkMetadata,
    title: str | None,
    rerank_score: float | None,
) -> dict[str, object]:
    """Return shared constructor fields for actual chunk subclasses."""
    embedding_id = f"embedding-{index}"
    return {
        "chunk_id": f"chunk-{index}",
        "title": title,
        "content": content,
        "metadata": metadata,
        "provenance": Provenance(
            source_file=f"{ticker}-{year}-10-k.json",
            page_number=metadata.page_number,
            section=metadata.section_name,
            subsection=metadata.subsection,
        ),
        "position": Position(start_index=index * 10, end_index=index * 20),
        "embedding_id": embedding_id,
        "embedding_model": "test-model",
        "score": None,
        "rerank_score": rerank_score,
    }


def make_result(
    *,
    index: int,
    ticker: str = "AAPL",
    year: int = 2023,
    chunk_kind: str = "narrative",
    content: str | None = None,
    score: float = 0.80,
    rerank_score: float | None = 0.90,
    rank: int | None = None,
    page_number: int | None = 10,
) -> RetrievalResult:
    """Create one RetrievalResult using real chunk subclasses."""
    resolved_content = content or f"Evidence {index} for {ticker} in {year}."
    if chunk_kind == "financial":
        metadata = make_metadata(
            ticker=ticker,
            year=year,
            chunk_type=ChunkType.FINANCIAL,
            statement_type=StatementType.INCOME_STATEMENT,
            metric_name="Revenue",
            page_number=page_number,
        )
        chunk = FinancialChunk(
            **common_chunk_fields(
                index=index,
                ticker=ticker,
                year=year,
                content=resolved_content,
                metadata=metadata,
                title="Revenue",
                rerank_score=rerank_score,
            ),
            metric_name="Revenue",
        )
    elif chunk_kind == "table_row":
        metadata = make_metadata(
            ticker=ticker,
            year=year,
            chunk_type=ChunkType.TABLE_ROW,
            table_type=TableType.FINANCIAL,
            row_index=4,
            statement_type=StatementType.INCOME_STATEMENT,
            metric_name="Revenue",
            page_number=page_number,
        )
        chunk = TableRowChunk(
            **common_chunk_fields(
                index=index,
                ticker=ticker,
                year=year,
                content=resolved_content,
                metadata=metadata,
                title="Revenue table row",
                rerank_score=rerank_score,
            ),
            row_index=4,
        )
    elif chunk_kind == "cross_reference":
        metadata = make_metadata(
            ticker=ticker,
            year=year,
            chunk_type=ChunkType.CROSS_REFERENCE,
            section_key="risk_factors",
            section_name="Risk Factors",
            page_number=page_number,
        )
        chunk = CrossReferenceChunk(
            **common_chunk_fields(
                index=index,
                ticker=ticker,
                year=year,
                content=resolved_content,
                metadata=metadata,
                title=None,
                rerank_score=rerank_score,
            ),
            target_section="Management Discussion and Analysis",
        )
    else:
        metadata = make_metadata(
            ticker=ticker,
            year=year,
            chunk_type=ChunkType.NARRATIVE,
            section_key="business",
            section_name="Business",
            page_number=page_number,
        )
        chunk = NarrativeChunk(
            **common_chunk_fields(
                index=index,
                ticker=ticker,
                year=year,
                content=resolved_content,
                metadata=metadata,
                title=f"Narrative {index}",
                rerank_score=rerank_score,
            )
        )

    return RetrievalResult(
        chunk=chunk,
        embedding_id=chunk.embedding_id,
        score=score,
        distance=score,
        rank=rank or index,
    )


def run_tests() -> None:
    """Execute all required ContextBuilder verification cases."""
    builder = ContextBuilder()
    query = make_query()

    package = builder.build(query, [])
    require(isinstance(package, ContextPackage), "Empty output is invalid.")
    equal(package.evidence_items, (), "empty evidence_items")
    equal(package.statistics.evidence_count, 0, "empty evidence_count")
    print("[PASS] Empty results")

    result = make_result(index=1)
    package = builder.build(query, [result])
    item = package.evidence_items[0]
    equal(item.chunk.content, result.chunk.content, "content")
    equal(item.chunk.metadata, result.chunk.metadata, "metadata")
    equal(item.chunk.provenance, result.chunk.provenance, "provenance")
    equal(item.retrieval_rank, result.rank, "rank")
    print("[PASS] Single evidence preservation")

    ranked = [
        make_result(index=1, score=0.9, rerank_score=0.99, rank=1),
        make_result(index=2, score=0.95, rerank_score=0.90, rank=2),
        make_result(index=3, score=0.97, rerank_score=0.85, rank=3),
    ]
    package = builder.build(query, ranked)
    equal(
        tuple(item.chunk_id for item in package.evidence_items),
        tuple(item.chunk.chunk_id for item in ranked),
        "rerank order",
    )
    print("[PASS] Ranked order preservation")

    comparison_query = make_query(
        tickers=("AAPL", "MSFT"),
        years=(2023,),
        comparison=True,
    )
    comparison_results = [
        make_result(index=1, ticker="AAPL", rank=1),
        make_result(index=2, ticker="AAPL", rank=2),
        make_result(index=3, ticker="MSFT", rank=3),
    ]
    package = ContextBuilder(
        ContextConfig(max_evidence_items=2)
    ).build(comparison_query, comparison_results)
    equal(
        set(package.statistics.companies_represented),
        {"AAPL", "MSFT"},
        "company coverage",
    )
    print("[PASS] Company coverage")

    multi_year_query = make_query(years=(2021, 2022, 2023))
    multi_year_results = [
        make_result(index=1, year=2021, rank=1),
        make_result(index=2, year=2022, rank=2),
        make_result(index=3, year=2023, rank=3),
    ]
    package = builder.build(multi_year_query, multi_year_results)
    equal(
        set(package.statistics.fiscal_years_represented),
        {2021, 2022, 2023},
        "year coverage",
    )
    print("[PASS] Multi-year coverage")

    duplicate_chunk = result.model_copy(deep=True)
    duplicate_chunk = RetrievalResult.model_validate(
        duplicate_chunk.model_copy(update={"score": 0.95, "rank": 2})
    )
    package = builder.build(query, [result, duplicate_chunk])
    equal(package.statistics.evidence_count, 1, "duplicate chunk count")
    print("[PASS] Duplicate chunk removal")

    other = make_result(index=2, rank=2)
    other_chunk = other.chunk.model_copy(
        deep=True,
        update={"embedding_id": result.embedding_id},
    )
    other = RetrievalResult.model_validate(
        other.model_copy(
            update={
                "chunk": other_chunk,
                "embedding_id": result.embedding_id,
            }
        )
    )
    package = builder.build(query, [result, other])
    equal(package.statistics.evidence_count, 1, "duplicate embedding count")
    print("[PASS] Duplicate embedding removal")

    missing = make_result(
        index=4,
        page_number=None,
        rerank_score=None,
        chunk_kind="cross_reference",
    )
    package = builder.build(query, [missing])
    missing_item = package.evidence_items[0]
    equal(missing_item.chunk.metadata.page_number, None, "missing page")
    equal(missing_item.chunk.provenance.page_number, None, "missing provenance page")
    equal(missing_item.rerank_score, None, "missing rerank score")
    print("[PASS] Missing optional metadata")

    narrative = make_result(index=5, chunk_kind="narrative")
    narrative_item = builder.build(query, [narrative]).evidence_items[0]
    equal(narrative_item.chunk.title, narrative.chunk.title, "narrative title")
    equal(narrative_item.chunk.metadata.section_name, "Business", "section")
    equal(narrative_item.chunk.content, narrative.chunk.content, "narrative content")
    print("[PASS] Narrative evidence")

    financial = make_result(index=6, chunk_kind="financial")
    financial_item = builder.build(query, [financial]).evidence_items[0]
    equal(financial_item.chunk.metric_name, "Revenue", "financial metric")
    equal(
        financial_item.chunk.metadata.statement_type,
        StatementType.INCOME_STATEMENT,
        "statement type",
    )
    print("[PASS] Financial evidence")

    table_row = make_result(index=7, chunk_kind="table_row")
    table_item = builder.build(query, [table_row]).evidence_items[0]
    equal(table_item.chunk.row_index, 4, "row_index")
    equal(table_item.chunk.metadata.table_type, TableType.FINANCIAL, "table_type")
    equal(table_item.chunk.metadata.metric_name, "Revenue", "table metric")
    print("[PASS] Table-row evidence")

    cross_reference = make_result(index=8, chunk_kind="cross_reference")
    cross_item = builder.build(query, [cross_reference]).evidence_items[0]
    equal(
        cross_item.chunk.target_section,
        "Management Discussion and Analysis",
        "target_section",
    )
    print("[PASS] Cross-reference evidence")

    score_item = builder.build(query, [financial]).evidence_items[0]
    equal(score_item.score, financial.score, "semantic score")
    equal(score_item.rerank_score, financial.chunk.rerank_score, "rerank score")
    print("[PASS] Score preservation")

    equal(
        score_item.chunk.metadata.source_file,
        financial.chunk.metadata.source_file,
        "source_file",
    )
    equal(
        score_item.chunk.metadata.parent_document,
        financial.chunk.metadata.parent_document,
        "parent_document",
    )
    equal(
        score_item.chunk.provenance,
        financial.chunk.provenance,
        "provenance",
    )
    print("[PASS] Provenance preservation")

    first = builder.build(query, ranked).model_dump(mode="json")
    second = builder.build(query, ranked).model_dump(mode="json")
    equal(first, second, "deterministic serialization")
    print("[PASS] Deterministic output")

    long_text = "A" * 200
    long_result = make_result(index=9, content=long_text)
    original_snapshot = long_result.model_dump(mode="python")
    limited_builder = ContextBuilder(
        ContextConfig(
            max_evidence_items=1,
            max_context_characters=50,
            max_item_characters=50,
            truncation_marker="[CUT]",
        )
    )
    package = limited_builder.build(query, [long_result])
    limited_item = package.evidence_items[0]
    equal(len(limited_item.chunk.content), 50, "truncated length")
    require(limited_item.chunk.content.endswith("[CUT]"), "Marker missing.")
    require(limited_item.content_truncated, "Truncation flag is false.")
    equal(
        long_result.model_dump(mode="python"),
        original_snapshot,
        "original result mutation",
    )
    equal(limited_item.chunk.metadata, long_result.chunk.metadata, "truncated metadata")
    equal(limited_item.chunk.provenance, long_result.chunk.provenance, "truncated provenance")
    print("[PASS] Context limit and deterministic truncation")

    comparison_years = make_query(
        tickers=("AAPL", "MSFT"),
        years=(2021, 2022, 2023),
        comparison=True,
    )
    evidence = [
        make_result(index=1, ticker="AAPL", year=2021, rank=1),
        make_result(index=2, ticker="AAPL", year=2022, rank=2),
        make_result(index=3, ticker="AAPL", year=2023, rank=3),
        make_result(index=4, ticker="MSFT", year=2021, rank=4),
        make_result(index=5, ticker="MSFT", year=2022, rank=5),
        make_result(index=6, ticker="MSFT", year=2023, rank=6),
    ]
    package = ContextBuilder(
        ContextConfig(max_evidence_items=6)
    ).build(comparison_years, evidence)
    equal(set(package.statistics.companies_represented), {"AAPL", "MSFT"}, "comparison companies")
    equal(set(package.statistics.fiscal_years_represented), {2021, 2022, 2023}, "comparison years")
    equal(package.filing_type, FilingType.TEN_K, "package filing type")
    require(
        all(
            item.chunk.metadata.filing_type == FilingType.TEN_K
            for item in package.evidence_items
        ),
        "Unsupported filing type was introduced.",
    )
    print("[PASS] Multi-year comparison and 10-K preservation")


def main() -> int:
    """Run verification and return a process exit code."""
    try:
        run_tests()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("CONTEXT BUILDER VERIFICATION FAILED")
        return 1
    print("CONTEXT BUILDER VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
