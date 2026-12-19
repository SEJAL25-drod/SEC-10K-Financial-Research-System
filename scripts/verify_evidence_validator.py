"""Verify EvidenceValidator with real schemas and no external services."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from context.context_builder import ContextBuilder
from schemas.chunk import FinancialChunk, NarrativeChunk, TableRowChunk
from schemas.chunk_metadata import ChunkMetadata
from schemas.common import Position, Provenance
from schemas.context_package import ContextPackage, EvidenceItem
from schemas.entity_scope import EntityScope, EntityScopeType
from schemas.enums import ChunkType, FilingType, StatementType, TableType
from schemas.evidence_validation import (
    EvidenceIssueCode,
    EvidenceIssueSeverity,
)
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata
from schemas.retrieval_result import RetrievalResult
from schemas.temporal_scope import TemporalScope, TemporalScopeType
from validation.evidence_validator import EvidenceValidator


class VerificationError(AssertionError):
    """Raised when an evidence-validation invariant fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def query(
    *,
    tickers: tuple[str, ...] = ("AAPL",),
    years: tuple[int, ...] = (2023,),
    scope: TemporalScope | None = None,
    comparison: bool = False,
    cross_entity: bool = False,
) -> ProcessedQuery:
    return ProcessedQuery(
        original_query="SEC evidence question",
        search_query="SEC evidence question",
        intent=QueryIntent.FINANCIAL_PERFORMANCE,
        metadata=QueryMetadata(
            tickers=tickers,
            fiscal_years=years,
            temporal_scope=scope or TemporalScope(
                scope_type=(
                    TemporalScopeType.SPECIFIC_YEAR
                    if len(years) == 1
                    else TemporalScopeType.MULTIPLE_YEARS
                )
            ),
            filing_type=FilingType.TEN_K,
            is_comparison=comparison,
            is_cross_entity_synthesis=cross_entity,
            entity_scope=EntityScope(
                scope_type=(
                    EntityScopeType.UNSPECIFIED
                    if not tickers
                    else EntityScopeType.COMPANY
                    if len(tickers) == 1
                    else EntityScopeType.MULTI_COMPANY
                ),
                entities=tickers,
            ),
        ),
    )


def result(
    index: int,
    *,
    ticker: str = "AAPL",
    year: int = 2023,
    content: str | None = None,
    kind: str = "narrative",
    page: int | None = 1,
) -> RetrievalResult:
    chunk_type = {
        "narrative": ChunkType.NARRATIVE,
        "financial": ChunkType.FINANCIAL,
        "table_row": ChunkType.TABLE_ROW,
    }[kind]
    metadata = ChunkMetadata(
        ticker=ticker,
        company_name=f"{ticker} Corporation",
        fiscal_year=year,
        filing_type=FilingType.TEN_K,
        chunk_type=chunk_type,
        parent_document=f"{ticker}-{year}-10-K",
        parent_id=None,
        section_key="financial_statements",
        section_name="Financial Statements",
        subsection=None,
        page_number=page,
        source_type="sec_filing",
        source_file=f"{ticker}-{year}.json",
        table_type=TableType.FINANCIAL if kind == "table_row" else None,
        table_subtype=None,
        semantic_label=None,
        row_index=2 if kind == "table_row" else None,
        statement_type=(
            StatementType.INCOME_STATEMENT
            if kind in {"financial", "table_row"}
            else None
        ),
        metric_name="Revenue" if kind in {"financial", "table_row"} else None,
        word_count=8,
        token_count=10,
    )
    fields = dict(
        chunk_id=f"chunk-{index}",
        title=f"Evidence {index}",
        content=content or f"Evidence for {ticker} fiscal year {year}.",
        metadata=metadata,
        provenance=Provenance(
            source_file=f"{ticker}-{year}.json",
            page_number=page,
            section="Financial Statements",
            subsection=None,
        ),
        position=Position(start_index=0, end_index=50),
        embedding_id=f"embedding-{index}",
        embedding_model="test-model",
        score=None,
        rerank_score=0.91,
    )
    if kind == "financial":
        chunk = FinancialChunk(**fields, metric_name="Revenue")
    elif kind == "table_row":
        chunk = TableRowChunk(**fields, row_index=2)
    else:
        chunk = NarrativeChunk(**fields)
    return RetrievalResult(
        chunk=chunk,
        embedding_id=chunk.embedding_id,
        score=0.85,
        distance=0.85,
        rank=index,
    )


def package(processed: ProcessedQuery, results: list[RetrievalResult]) -> ContextPackage:
    return ContextBuilder().build(processed, results)


def codes(validated: object) -> set[EvidenceIssueCode]:
    return {issue.code for issue in validated.report.issues}


def hard_count(validated: object) -> int:
    return sum(
        issue.severity == EvidenceIssueSeverity.HARD
        for issue in validated.report.issues
    )


def unsafe_context(
    base: ContextPackage,
    *,
    evidence_items: tuple[EvidenceItem, ...] | None = None,
    filing_type: FilingType | None = None,
) -> ContextPackage:
    """Bypass Pydantic only to verify defensive hard-validation paths."""
    return ContextPackage.model_construct(
        original_query=base.original_query,
        search_query=base.search_query,
        intent=base.intent,
        query_metadata=base.query_metadata,
        filing_type=filing_type or base.filing_type,
        evidence_items=evidence_items or base.evidence_items,
        statistics=base.statistics,
    )


def run_tests() -> None:
    validator = EvidenceValidator()

    validated = validator.validate(package(query(), []))
    require(validated.report.valid_evidence_count == 0, "Empty context failed.")
    print("[PASS] Empty ContextPackage")

    valid_context = package(query(), [result(1)])
    validated = validator.validate(valid_context)
    require(validated.report.valid_evidence_count == 1 and hard_count(validated) == 0, "Valid AAPL evidence failed.")
    print("[PASS] Valid single-company evidence")

    bad_filing = unsafe_context(valid_context, filing_type=FilingType.TEN_Q)
    validated = validator.validate(bad_filing)
    require(EvidenceIssueCode.PACKAGE_FILING_TYPE_MISMATCH in codes(validated), "Non-10-K package passed.")
    print("[PASS] Package 10-K enforcement")

    validated = validator.validate(package(query(), [result(2, ticker="MSFT")]))
    require(EvidenceIssueCode.TICKER_MISMATCH in codes(validated), "Ticker mismatch passed.")
    print("[PASS] Explicit ticker mismatch")

    comparison = query(tickers=("AAPL", "MSFT"), comparison=True)
    validated = validator.validate(package(comparison, [result(3), result(4, ticker="MSFT")]))
    require(validated.report.valid_evidence_count == 2, "Comparison evidence failed.")
    print("[PASS] Multiple-company comparison")

    broad = query(tickers=(), years=(), scope=TemporalScope(), cross_entity=True)
    validated = validator.validate(package(broad, [result(5), result(6, ticker="MSFT")]))
    require(validated.report.valid_evidence_count == 2, "Broad query invented restrictions.")
    print("[PASS] No explicit ticker and industry behavior")

    validated = validator.validate(package(query(), [result(7)]))
    require(validated.report.valid_evidence_count == 1, "Correct year failed.")
    print("[PASS] Correct fiscal year")

    validated = validator.validate(package(query(), [result(8, year=2022)]))
    require(EvidenceIssueCode.FISCAL_YEAR_MISMATCH in codes(validated), "Wrong year passed.")
    print("[PASS] Wrong fiscal year")

    multi = query(years=(2021, 2022, 2023))
    validated = validator.validate(package(multi, [result(9, year=2021), result(10, year=2022), result(11, year=2023)]))
    require(validated.report.valid_evidence_count == 3, "Multiple years failed.")
    print("[PASS] Multiple requested years")

    ranged = query(
        years=(2020, 2023),
        scope=TemporalScope(scope_type=TemporalScopeType.RANGE, start_year=2020, end_year=2023),
    )
    validated = validator.validate(package(ranged, [result(12, year=2020), result(13, year=2021), result(14, year=2022), result(15, year=2023)]))
    require(validated.report.valid_evidence_count == 4, "Range evidence failed.")
    print("[PASS] Inclusive year range")

    comparative = result(
        16,
        content="Revenue 2023: 100; 2022: 90; 2021: 80.",
        kind="table_row",
    )
    validated = validator.validate(package(query(), [comparative]))
    require(validated.report.valid_evidence_count == 1, "Comparative table was rejected.")
    require(EvidenceIssueCode.COMPARATIVE_YEARS_IN_CONTENT in codes(validated), "Comparative-year diagnostic missing.")
    print("[PASS] Comparative table years remain valid")

    validated = validator.validate(package(multi, [result(17, year=2021), result(18, year=2023)]))
    require(validated.report.missing_requested_years == (2022,), "Missing year was not reported.")
    print("[PASS] Missing requested year diagnostic")

    base = package(query(), [result(19), result(20)])
    first, second = base.evidence_items
    duplicate_chunk = second.model_copy(update={"chunk_id": first.chunk_id, "chunk": first.chunk})
    duplicate_context = unsafe_context(base, evidence_items=(first, duplicate_chunk))
    validated = validator.validate(duplicate_context)
    require(EvidenceIssueCode.DUPLICATE_CHUNK_ID in codes(validated), "Duplicate chunk passed.")
    print("[PASS] Duplicate chunk validation")

    duplicate_embedding = second.model_copy(update={"embedding_id": first.embedding_id})
    duplicate_context = unsafe_context(base, evidence_items=(first, duplicate_embedding))
    validated = validator.validate(duplicate_context)
    require(EvidenceIssueCode.DUPLICATE_EMBEDDING_ID in codes(validated), "Duplicate embedding passed.")
    print("[PASS] Duplicate embedding validation")

    missing_page = package(query(), [result(21, page=None)])
    validated = validator.validate(missing_page)
    require(validated.report.valid_evidence_count == 1, "Optional page was treated as hard failure.")
    require(EvidenceIssueCode.MISSING_OPTIONAL_PROVENANCE in codes(validated), "Missing-page warning absent.")
    print("[PASS] Optional provenance diagnostic")

    item = valid_context.evidence_items[0]
    blank_provenance = item.chunk.provenance.model_construct(
        source_file="",
        page_number=item.chunk.provenance.page_number,
        section=item.chunk.provenance.section,
        subsection=item.chunk.provenance.subsection,
    )
    bad_chunk = item.chunk.model_copy(update={"provenance": blank_provenance})
    bad_item = item.model_copy(update={"chunk": bad_chunk})
    validated = validator.validate(unsafe_context(valid_context, evidence_items=(bad_item,)))
    require(EvidenceIssueCode.MISSING_REQUIRED_PROVENANCE in codes(validated), "Missing source_file passed.")
    print("[PASS] Required provenance validation")

    blank_chunk = item.chunk.model_copy(update={"content": "   "})
    blank_item = item.model_copy(update={"chunk": blank_chunk})
    validated = validator.validate(unsafe_context(valid_context, evidence_items=(blank_item,)))
    require(EvidenceIssueCode.EMPTY_CONTENT in codes(validated), "Empty content passed.")
    print("[PASS] Empty content validation")

    bad_rank = item.model_copy(update={"retrieval_rank": 0})
    validated = validator.validate(unsafe_context(valid_context, evidence_items=(bad_rank,)))
    require(EvidenceIssueCode.INVALID_RETRIEVAL_RANK in codes(validated), "Invalid rank passed.")
    print("[PASS] Rank validation")

    bad_score = item.model_copy(update={"score": float("nan")})
    validated = validator.validate(unsafe_context(valid_context, evidence_items=(bad_score,)))
    require(EvidenceIssueCode.INVALID_SCORE in codes(validated), "Invalid score passed.")
    print("[PASS] Score validation")

    financial = package(query(), [result(22, kind="financial")])
    table = package(query(), [result(23, kind="table_row")])
    require(validator.validate(financial).report.valid_evidence_count == 1, "Financial evidence failed.")
    require(validator.validate(table).report.valid_evidence_count == 1, "Table evidence failed.")
    print("[PASS] Financial and table evidence")

    risk = result(24, content="The company identifies operational risks.")
    require(validator.validate(package(query(), [risk])).report.valid_evidence_count == 1, "Narrative evidence failed.")
    print("[PASS] Narrative risk evidence")

    uneven_results = [result(30 + i) for i in range(5)] + [result(40 + i, ticker="MSFT") for i in range(2)]
    validated = validator.validate(package(comparison, uneven_results))
    require(validated.report.valid_evidence_count == 7, "Uneven comparison was rejected.")
    require(validated.report.missing_requested_companies == (), "Present company was reported missing.")
    print("[PASS] Uneven cross-company evidence")

    first_run = validator.validate(valid_context).model_dump(mode="json")
    second_run = validator.validate(valid_context).model_dump(mode="json")
    require(first_run == second_run, "Validation is not deterministic.")
    print("[PASS] Deterministic validation")

    item_metadata = item.chunk.metadata.model_construct(
        **{
            **item.chunk.metadata.model_dump(mode="python"),
            "filing_type": FilingType.TEN_Q,
        }
    )
    non_ten_k_chunk = item.chunk.model_copy(update={"metadata": item_metadata})
    non_ten_k_item = item.model_copy(update={"chunk": non_ten_k_chunk})
    validated = validator.validate(unsafe_context(valid_context, evidence_items=(non_ten_k_item,)))
    require(EvidenceIssueCode.EVIDENCE_FILING_TYPE_MISMATCH in codes(validated), "Non-10-K evidence passed.")
    print("[PASS] Evidence-level 10-K enforcement")


def main() -> int:
    try:
        run_tests()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("EVIDENCE VALIDATOR VERIFICATION FAILED")
        return 1
    print("EVIDENCE VALIDATOR VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
