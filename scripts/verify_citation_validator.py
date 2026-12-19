"""Offline verification for deterministic final citation validation."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from context.context_builder import ContextBuilder
from schemas.answer import (
    AnswerCitation,
    AnswerClaim,
    GeneratedAnswer,
    GroundingStatus,
)
from schemas.chunk import FinancialChunk, NarrativeChunk, TableRowChunk
from schemas.chunk_metadata import ChunkMetadata
from schemas.citation_validation import CitationIssueCode
from schemas.common import Position, Provenance
from schemas.entity_scope import EntityScope, EntityScopeType
from schemas.enums import ChunkType, FilingType, StatementType, TableType
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata
from schemas.retrieval_result import RetrievalResult
from schemas.temporal_scope import TemporalScope, TemporalScopeType
from validation.citation_validator import CitationValidator
from validation.evidence_validator import EvidenceValidator


class VerificationError(AssertionError):
    """Raised when a citation-validation invariant fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def make_query(
    *,
    text: str = "What was AAPL revenue in 2023?",
    tickers: tuple[str, ...] = ("AAPL",),
    years: tuple[int, ...] = (2023,),
    comparison: bool = False,
    intent: QueryIntent = QueryIntent.REVENUE_AND_GROWTH,
) -> ProcessedQuery:
    return ProcessedQuery(
        original_query=text,
        search_query=text,
        intent=intent,
        metadata=QueryMetadata(
            tickers=tickers,
            fiscal_years=years,
            temporal_scope=TemporalScope(
                scope_type=(
                    TemporalScopeType.UNSPECIFIED
                    if not years
                    else TemporalScopeType.SPECIFIC_YEAR
                    if len(years) == 1
                    else TemporalScopeType.MULTIPLE_YEARS
                )
            ),
            filing_type=FilingType.TEN_K,
            is_comparison=comparison,
            is_cross_entity_synthesis=False,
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


def make_result(
    index: int,
    *,
    ticker: str = "AAPL",
    year: int = 2023,
    kind: str = "narrative",
    content: str | None = None,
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
        page_number=10 + index,
        source_type="sec_filing",
        source_file=f"{ticker}-{year}.json",
        table_type=TableType.FINANCIAL if kind == "table_row" else None,
        table_subtype=None,
        semantic_label=None,
        row_index=3 if kind == "table_row" else None,
        statement_type=(
            StatementType.INCOME_STATEMENT
            if kind in {"financial", "table_row"}
            else None
        ),
        metric_name="Revenue" if kind in {"financial", "table_row"} else None,
        word_count=10,
        token_count=12,
    )
    embedding_id = f"embedding-{index}"
    fields: dict[str, Any] = {
        "chunk_id": f"chunk-{index}",
        "title": f"Evidence {index}",
        "content": content or f"{ticker} revenue evidence for {year}.",
        "metadata": metadata,
        "provenance": Provenance(
            source_file=f"{ticker}-{year}.json",
            page_number=10 + index,
            section="Financial Statements",
            subsection=None,
        ),
        "position": Position(start_index=0, end_index=100),
        "embedding_id": embedding_id,
        "embedding_model": "test-model",
        "score": None,
        "rerank_score": 0.95,
    }
    if kind == "financial":
        chunk = FinancialChunk(**fields, metric_name="Revenue")
    elif kind == "table_row":
        chunk = TableRowChunk(**fields, row_index=3)
    else:
        chunk = NarrativeChunk(**fields)
    return RetrievalResult(
        chunk=chunk,
        embedding_id=embedding_id,
        score=0.9,
        distance=0.9,
        rank=index,
    )


def make_evidence(query: ProcessedQuery, results: list[RetrievalResult]):
    return EvidenceValidator().validate(ContextBuilder().build(query, results))


def citation(item: object, number: int = 1, **updates: Any) -> AnswerCitation:
    metadata = item.chunk.metadata
    provenance = item.chunk.provenance
    values: dict[str, Any] = {
        "citation_number": number,
        "chunk_id": item.chunk_id,
        "embedding_id": item.embedding_id,
        "ticker": metadata.ticker,
        "fiscal_year": metadata.fiscal_year,
        "filing_type": metadata.filing_type,
        "source_file": provenance.source_file,
        "page_number": provenance.page_number,
        "section": provenance.section,
        "subsection": provenance.subsection,
    }
    values.update(updates)
    return AnswerCitation(**values)


def answer(
    query: ProcessedQuery,
    citations: tuple[AnswerCitation, ...],
    *,
    claims: tuple[AnswerClaim, ...] | None = None,
    insufficient: bool = False,
) -> GeneratedAnswer:
    return GeneratedAnswer(
        original_query=query.original_query,
        answer_text=(
            "The provided 10-K evidence does not contain sufficient information."
            if insufficient
            else "The answer is supported by the cited SEC 10-K evidence."
        ),
        intent=query.intent,
        grounding_status=(
            GroundingStatus.INSUFFICIENT_EVIDENCE
            if insufficient
            else GroundingStatus.GROUNDED
        ),
        insufficient_evidence=insufficient,
        claims=(
            claims
            if claims is not None
            else tuple(
                AnswerClaim(
                    claim_number=index,
                    text=f"Supported claim {index}.",
                    citation_numbers=(item.citation_number,),
                )
                for index, item in enumerate(citations, start=1)
            )
        ),
        citations=citations,
    )


def unsafe_answer(
    base: GeneratedAnswer,
    **updates: Any,
) -> GeneratedAnswer:
    """Create an intentionally modified answer without converting models to dictionaries."""
    return base.model_copy(
        update=updates,
        deep=True,
    )


def issue_codes(result: object) -> set[CitationIssueCode]:
    return {issue.code for issue in (*result.errors, *result.warnings)}


def validate(query: ProcessedQuery, evidence: object, generated: GeneratedAnswer):
    return CitationValidator().validate(query, evidence, generated)


def run_tests() -> None:
    q = make_query()
    ev = make_evidence(q, [make_result(1)])
    item = ev.valid_evidence_items[0]
    valid_answer = answer(q, (citation(item),))

    empty = unsafe_answer(valid_answer, answer_text="")
    result = validate(q, ev, empty)
    require(CitationIssueCode.EMPTY_ANSWER in issue_codes(result), "Empty answer passed.")
    print("[PASS] Empty answer")

    result = validate(q, ev, valid_answer)
    require(result.is_valid and result.validated_citation_count == 1, "Valid citation failed.")
    print("[PASS] Valid single citation")

    for kind, label in (("financial", "financial"), ("narrative", "narrative"), ("table_row", "table-row")):
        typed_ev = make_evidence(q, [make_result(1, kind=kind)])
        typed_answer = answer(q, (citation(typed_ev.valid_evidence_items[0]),))
        require(validate(q, typed_ev, typed_answer).is_valid, f"Valid {label} citation failed.")
        print(f"[PASS] Valid {label} citation")

    compare_q = make_query(
        text="Compare AAPL and MSFT revenue in 2023.",
        tickers=("AAPL", "MSFT"),
        comparison=True,
    )
    compare_ev = make_evidence(
        compare_q,
        [make_result(1, ticker="AAPL"), make_result(2, ticker="MSFT")],
    )
    compare_answer = answer(
        compare_q,
        tuple(
            citation(evidence_item, number)
            for number, evidence_item in enumerate(
                compare_ev.valid_evidence_items,
                start=1,
            )
        ),
    )
    require(validate(compare_q, compare_ev, compare_answer).is_valid, "Multi-company validation failed.")
    print("[PASS] Multi-company citation validation")

    years_q = make_query(
        text="How did AAPL revenue change from 2021 to 2023?",
        years=(2021, 2022, 2023),
    )
    years_ev = make_evidence(
        years_q,
        [make_result(1, year=2021), make_result(2, year=2022), make_result(3, year=2023)],
    )
    years_answer = answer(
        years_q,
        tuple(citation(x, i) for i, x in enumerate(years_ev.valid_evidence_items, 1)),
    )
    require(validate(years_q, years_ev, years_answer).is_valid, "Multi-year validation failed.")
    print("[PASS] Multi-year citation validation")

    missing_number = unsafe_answer(
        valid_answer,
        claims=(AnswerClaim.model_construct(claim_number=1, text="Claim", citation_numbers=(99,)),),
    )
    require(CitationIssueCode.UNKNOWN_CITATION_NUMBER in issue_codes(validate(q, ev, missing_number)), "Missing number passed.")
    print("[PASS] Missing citation number")

    mutations = (
        ("chunk_id", "unknown", CitationIssueCode.UNKNOWN_EVIDENCE_CHUNK),
        ("embedding_id", "wrong", CitationIssueCode.EMBEDDING_ID_MISMATCH),
        ("ticker", "MSFT", CitationIssueCode.TICKER_MISMATCH),
        ("fiscal_year", 2022, CitationIssueCode.FISCAL_YEAR_MISMATCH),
        ("source_file", "wrong.json", CitationIssueCode.SOURCE_FILE_MISMATCH),
        ("page_number", 999, CitationIssueCode.PAGE_NUMBER_MISMATCH),
        ("section", "Risk Factors", CitationIssueCode.SECTION_MISMATCH),
    )
    for field, value, expected in mutations:
        bad_citation = citation(item).model_copy(update={field: value})
        bad = unsafe_answer(valid_answer, citations=(bad_citation,))
        require(expected in issue_codes(validate(q, ev, bad)), f"{field} mismatch passed.")
        print(f"[PASS] Wrong {field}")

    bad_filing = citation(item).model_construct(
        **{
            **citation(item).model_dump(mode="python"),
            "filing_type": FilingType.TEN_Q,
        }
    )
    bad = unsafe_answer(valid_answer, citations=(bad_filing,))
    require(CitationIssueCode.FILING_TYPE_MISMATCH in issue_codes(validate(q, ev, bad)), "Wrong filing passed.")
    print("[PASS] Wrong filing type and 10-K enforcement")

    incomplete_ev = make_evidence(compare_q, [make_result(1, ticker="AAPL")])
    incomplete_answer = answer(compare_q, (citation(incomplete_ev.valid_evidence_items[0]),))
    require(CitationIssueCode.MISSING_COMPANY_COVERAGE in issue_codes(validate(compare_q, incomplete_ev, incomplete_answer)), "Missing company passed.")
    print("[PASS] Missing company coverage")

    incomplete_year_ev = make_evidence(years_q, [make_result(1, year=2021), make_result(3, year=2023)])
    incomplete_year_answer = answer(
        years_q,
        tuple(citation(x, i) for i, x in enumerate(incomplete_year_ev.valid_evidence_items, 1)),
    )
    require(CitationIssueCode.MISSING_FISCAL_YEAR_COVERAGE in issue_codes(validate(years_q, incomplete_year_ev, incomplete_year_answer)), "Missing year passed.")
    print("[PASS] Missing fiscal-year coverage")

    duplicate_ref = unsafe_answer(
        valid_answer,
        claims=(AnswerClaim.model_construct(claim_number=1, text="Claim", citation_numbers=(1, 1)),),
    )
    duplicate_result = validate(q, ev, duplicate_ref)
    require(duplicate_result.is_valid and CitationIssueCode.DUPLICATE_CITATION_REFERENCE in issue_codes(duplicate_result), "Duplicate reference handling failed.")
    print("[PASS] Duplicate citation reference")

    nonconsecutive = unsafe_answer(
        valid_answer,
        citations=(citation(item, number=2),),
        claims=(AnswerClaim.model_construct(claim_number=1, text="Claim", citation_numbers=(2,)),),
    )
    require(CitationIssueCode.NON_CONSECUTIVE_CITATION_NUMBERS in issue_codes(validate(q, ev, nonconsecutive)), "Nonconsecutive citations passed.")
    print("[PASS] Non-consecutive citation numbers")

    no_citations = unsafe_answer(
        valid_answer,
        claims=(AnswerClaim.model_construct(claim_number=1, text="Claim", citation_numbers=()),),
    )
    require(CitationIssueCode.CLAIM_WITHOUT_CITATION in issue_codes(validate(q, ev, no_citations)), "Uncited claim passed.")
    print("[PASS] Claim with zero citations")

    removed_ev = make_evidence(q, [make_result(1, ticker="MSFT")])
    removed_answer = answer(q, (citation(removed_ev.context.evidence_items[0]),))
    require(CitationIssueCode.REMOVED_EVIDENCE_REFERENCE in issue_codes(validate(q, removed_ev, removed_answer)), "Removed evidence citation passed.")
    print("[PASS] Citation to removed evidence")

    comparative_ev = make_evidence(
        q,
        [make_result(1, kind="table_row", content="Revenue | 2023 | 2022 | 2021")],
    )
    comparative_answer = answer(q, (citation(comparative_ev.valid_evidence_items[0]),))
    require(validate(q, comparative_ev, comparative_answer).is_valid, "Comparative years were incorrectly rejected.")
    print("[PASS] Comparative-year table handling")

    shared = unsafe_answer(
        valid_answer,
        claims=(
            AnswerClaim(claim_number=1, text="Claim one", citation_numbers=(1,)),
            AnswerClaim(claim_number=2, text="Claim two", citation_numbers=(1,)),
        ),
    )
    require(validate(q, ev, shared).is_valid, "Shared citation failed.")
    print("[PASS] Multiple claims sharing one citation")

    multi_claim = AnswerClaim(claim_number=1, text="Combined claim", citation_numbers=(1, 2))
    two_answer = answer(compare_q, compare_answer.citations, claims=(multi_claim,))
    require(validate(compare_q, compare_ev, two_answer).is_valid, "Multiple citation support failed.")
    print("[PASS] Multiple citations supporting one claim")

    answer_snapshot = deepcopy(valid_answer.model_dump(mode="python"))
    evidence_snapshot = deepcopy(ev.model_dump(mode="python"))
    first_result = validate(q, ev, valid_answer)
    second_result = validate(q, ev, valid_answer)
    require(first_result.model_dump(mode="json") == second_result.model_dump(mode="json"), "Validation is nondeterministic.")
    require(valid_answer.model_dump(mode="python") == answer_snapshot, "Answer was mutated.")
    require(ev.model_dump(mode="python") == evidence_snapshot, "Evidence was mutated.")
    print("[PASS] Deterministic validation and no mutation")

    empty_ev = make_evidence(q, [])
    insufficient = answer(q, (), claims=(), insufficient=True)
    empty_result = validate(q, empty_ev, insufficient)
    require(empty_result.is_valid and CitationIssueCode.EMPTY_VALIDATED_EVIDENCE in issue_codes(empty_result), "Empty evidence handling failed.")
    print("[PASS] Empty evidence")


def main() -> int:
    try:
        run_tests()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("CITATION VALIDATOR VERIFICATION FAILED")
        return 1
    print("CITATION VALIDATOR VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
