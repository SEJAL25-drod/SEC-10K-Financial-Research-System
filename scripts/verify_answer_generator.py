"""Verify AnswerGenerator locally with deterministic structured LLM doubles."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Final, Mapping

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from context.context_builder import ContextBuilder
from generation.answer_generator import (
    AnswerGenerationError,
    AnswerGenerationInputError,
    AnswerGenerator,
    AnswerOutputValidationError,
)
from schemas.answer import GeneratedAnswer, GroundingStatus
from schemas.chunk import FinancialChunk, NarrativeChunk, TableRowChunk
from schemas.chunk_metadata import ChunkMetadata
from schemas.common import Position, Provenance
from schemas.entity_scope import EntityScope, EntityScopeType
from schemas.enums import ChunkType, FilingType, StatementType, TableType
from schemas.processed_query import ProcessedQuery
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata
from schemas.retrieval_result import RetrievalResult
from schemas.temporal_scope import TemporalScope, TemporalScopeType
from validation.evidence_validator import EvidenceValidator


class VerificationError(AssertionError):
    """Raised when an answer-generator invariant fails."""


class FakeStructuredLLMClient:
    """Return one configured structured response without network access."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = dict(payload)
        self.call_count = 0
        self.last_system_prompt: str | None = None
        self.last_user_prompt: str | None = None
        self.last_schema: Mapping[str, Any] | None = None

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        self.call_count += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        self.last_schema = response_schema
        return dict(self.payload)


class FailingStructuredLLMClient:
    """Simulate a provider failure."""

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        raise TimeoutError("Simulated answer-model timeout.")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def equal(actual: object, expected: object, name: str) -> None:
    if actual != expected:
        raise VerificationError(
            f"{name} mismatch: actual={actual!r}, expected={expected!r}."
        )


def make_query(
    *,
    text: str = "What was AAPL revenue in 2023?",
    intent: QueryIntent = QueryIntent.REVENUE_AND_GROWTH,
    tickers: tuple[str, ...] = ("AAPL",),
    years: tuple[int, ...] = (2023,),
    comparison: bool = False,
) -> ProcessedQuery:
    scope = TemporalScope(
        scope_type=(
            TemporalScopeType.UNSPECIFIED
            if not years
            else TemporalScopeType.SPECIFIC_YEAR
            if len(years) == 1
            else TemporalScopeType.MULTIPLE_YEARS
        )
    )
    return ProcessedQuery(
        original_query=text,
        search_query=text.strip(),
        intent=intent,
        metadata=QueryMetadata(
            tickers=tickers,
            fiscal_years=years,
            temporal_scope=scope,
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
    page: int | None = 10,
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
        source_file=f"{ticker}-{year}-10-k.json",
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
        word_count=12,
        token_count=15,
    )
    embedding_id = f"embedding-{index}"
    fields: dict[str, Any] = {
        "chunk_id": f"chunk-{index}",
        "title": f"Evidence {index}",
        "content": content or f"{ticker} reported revenue evidence for {year}.",
        "metadata": metadata,
        "provenance": Provenance(
            source_file=f"{ticker}-{year}-10-k.json",
            page_number=page,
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
        score=0.88,
        distance=0.88,
        rank=index,
    )


def validated(query: ProcessedQuery, results: list[RetrievalResult]):
    context = ContextBuilder().build(query, results)
    return EvidenceValidator().validate(context)


def payload(
    *,
    answer_text: str = "AAPL reported revenue of $100 billion in 2023.",
    grounding_status: str = "grounded",
    insufficient_evidence: bool = False,
    claims: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "answer_text": answer_text,
        "grounding_status": grounding_status,
        "insufficient_evidence": insufficient_evidence,
        "claims": claims
        if claims is not None
        else [
            {
                "text": "AAPL reported revenue of $100 billion in 2023.",
                "evidence_chunk_ids": ["chunk-1"],
            }
        ],
    }


def generate(
    query: ProcessedQuery,
    evidence: object,
    response: Mapping[str, Any],
) -> tuple[GeneratedAnswer, FakeStructuredLLMClient]:
    client = FakeStructuredLLMClient(response)
    answer = AnswerGenerator(client).generate(query, evidence)
    return answer, client


def expect_output_error(operation: object) -> None:
    try:
        operation()  # type: ignore[operator]
    except AnswerOutputValidationError:
        return
    raise VerificationError("Expected AnswerOutputValidationError was not raised.")


def run_tests() -> None:
    query = make_query()

    empty_client = FakeStructuredLLMClient(payload())
    empty_answer = AnswerGenerator(empty_client).generate(query, validated(query, []))
    require(empty_answer.insufficient_evidence, "Empty evidence was not insufficient.")
    equal(empty_answer.grounding_status, GroundingStatus.INSUFFICIENT_EVIDENCE, "status")
    equal(empty_client.call_count, 0, "empty-evidence LLM calls")
    print("[PASS] Empty evidence and deterministic insufficiency")

    financial = make_result(
        1,
        kind="financial",
        content="Revenue was $100 billion in 2023.",
    )
    answer, client = generate(query, validated(query, [financial]), payload())
    require(isinstance(answer, GeneratedAnswer), "Output is not GeneratedAnswer.")
    equal(answer.citations[0].chunk_id, "chunk-1", "financial citation")
    require("$100 billion" in client.last_user_prompt, "Financial units were not preserved.")
    print("[PASS] Single financial evidence and unit preservation")

    narrative = make_result(
        1,
        content="The company identified supply-chain disruption as a risk.",
    )
    risk_query = make_query(
        text="What risks did AAPL identify in 2023?",
        intent=QueryIntent.RISK,
    )
    risk_payload = payload(
        answer_text="AAPL identified supply-chain disruption as a risk.",
        claims=[
            {
                "text": "AAPL identified supply-chain disruption as a risk.",
                "evidence_chunk_ids": ["chunk-1"],
            }
        ],
    )
    answer, _ = generate(risk_query, validated(risk_query, [narrative]), risk_payload)
    equal(answer.intent, QueryIntent.RISK, "risk intent")
    print("[PASS] Single narrative evidence")

    table = make_result(
        1,
        kind="table_row",
        content="Revenue | 2023 $100B | 2022 $90B | 2021 $80B",
    )
    table_answer, table_client = generate(query, validated(query, [table]), payload())
    require("row_index" in table_client.last_user_prompt, "Table-row metadata missing.")
    equal(table_answer.citations[0].fiscal_year, 2023, "table filing year")
    print("[PASS] Table-row and comparative-year evidence")

    compare_query = make_query(
        text="Compare AAPL and MSFT revenue in 2023.",
        tickers=("AAPL", "MSFT"),
        comparison=True,
    )
    comparison_evidence = validated(
        compare_query,
        [
            make_result(1, ticker="AAPL", content="AAPL revenue was $100B."),
            make_result(2, ticker="MSFT", content="MSFT revenue was $90B."),
        ],
    )
    comparison_payload = payload(
        answer_text="AAPL reported $100B and MSFT reported $90B in their 2023 evidence.",
        claims=[
            {"text": "AAPL reported $100B.", "evidence_chunk_ids": ["chunk-1"]},
            {"text": "MSFT reported $90B.", "evidence_chunk_ids": ["chunk-2"]},
        ],
    )
    answer, _ = generate(compare_query, comparison_evidence, comparison_payload)
    equal(tuple(c.ticker for c in answer.citations), ("AAPL", "MSFT"), "company citations")
    print("[PASS] Multi-company attribution")

    multi_year_query = make_query(
        text="How did AAPL revenue change from 2021 to 2023?",
        years=(2021, 2022, 2023),
    )
    multi_year_evidence = validated(
        multi_year_query,
        [
            make_result(1, year=2021),
            make_result(2, year=2022),
            make_result(3, year=2023),
        ],
    )
    multi_payload = payload(
        answer_text="The supplied evidence covers AAPL filings for 2021, 2022, and 2023.",
        claims=[
            {
                "text": "The evidence covers filings for 2021, 2022, and 2023.",
                "evidence_chunk_ids": ["chunk-1", "chunk-2", "chunk-3"],
            }
        ],
    )
    answer, _ = generate(multi_year_query, multi_year_evidence, multi_payload)
    equal(tuple(c.fiscal_year for c in answer.citations), (2021, 2022, 2023), "year citations")
    print("[PASS] Multi-year attribution")

    missing_company_evidence = validated(
        compare_query,
        [make_result(1, ticker="AAPL")],
    )
    limited_payload = payload(
        answer_text="AAPL evidence is available, but the comparison is incomplete because no valid MSFT evidence was supplied.",
        grounding_status="insufficient_evidence",
        insufficient_evidence=True,
        claims=[
            {
                "text": "Valid AAPL evidence is available.",
                "evidence_chunk_ids": ["chunk-1"],
            }
        ],
    )
    answer, _ = generate(compare_query, missing_company_evidence, limited_payload)
    require(answer.insufficient_evidence, "Missing-company answer was not limited.")
    print("[PASS] Missing company evidence")

    missing_year_evidence = validated(
        multi_year_query,
        [make_result(1, year=2021), make_result(3, year=2023)],
    )
    answer, _ = generate(multi_year_query, missing_year_evidence, limited_payload | {
        "answer_text": "Evidence is available for 2021 and 2023, but not 2022.",
        "claims": [{"text": "Evidence covers 2021 and 2023.", "evidence_chunk_ids": ["chunk-1", "chunk-3"]}],
    })
    require(answer.insufficient_evidence, "Missing-year answer was not limited.")
    print("[PASS] Missing fiscal-year evidence")

    equal(answer.citations[0].source_file, "AAPL-2021-10-k.json", "source_file")
    equal(answer.citations[0].embedding_id, "embedding-1", "embedding_id")
    print("[PASS] Citation provenance preservation")

    expect_output_error(
        lambda: generate(
            query,
            validated(query, [financial]),
            payload(claims=[{"text": "Unsupported.", "evidence_chunk_ids": ["missing-chunk"]}]),
        )
    )
    print("[PASS] Invalid citation rejection")

    duplicate_refs = payload(
        claims=[
            {
                "text": "Supported claim.",
                "evidence_chunk_ids": ["chunk-1", "chunk-1"],
            }
        ]
    )
    answer, _ = generate(query, validated(query, [financial]), duplicate_refs)
    equal(len(answer.citations), 1, "duplicate citation count")
    print("[PASS] Duplicate evidence-reference handling")

    invalid_context = ContextBuilder().build(query, [])
    invalid_validated = EvidenceValidator().validate(invalid_context)
    answer = AnswerGenerator(FakeStructuredLLMClient(payload())).generate(
        query,
        invalid_validated,
    )
    require(answer.insufficient_evidence, "Empty-content protection failed.")
    print("[PASS] Empty content protection through validated evidence")

    expect_output_error(
        lambda: generate(
            query,
            validated(query, [financial]),
            payload(claims=[{"text": "Uncited claim.", "evidence_chunk_ids": []}]),
        )
    )
    print("[PASS] Unsupported uncited claim protection")

    try:
        AnswerGenerator(FailingStructuredLLMClient()).generate(
            query,
            validated(query, [financial]),
        )
    except AnswerGenerationError as exc:
        require(exc.__cause__ is not None, "LLM failure cause was not preserved.")
    else:
        raise VerificationError("LLM failure did not propagate.")
    print("[PASS] LLM failure propagation")

    expect_output_error(
        lambda: generate(
            query,
            validated(query, [financial]),
            {"answer_text": "Missing fields"},
        )
    )
    print("[PASS] Malformed LLM response")

    empty_one = AnswerGenerator(FakeStructuredLLMClient(payload())).generate(
        query,
        validated(query, []),
    ).model_dump(mode="json")
    empty_two = AnswerGenerator(FakeStructuredLLMClient(payload())).generate(
        query,
        validated(query, []),
    ).model_dump(mode="json")
    equal(empty_one, empty_two, "deterministic insufficient answer")
    print("[PASS] Deterministic non-LLM behavior")

    bad_query = query.model_copy(
        update={
            "metadata": query.metadata.model_construct(
                **{
                    **query.metadata.model_dump(mode="python"),
                    "filing_type": FilingType.TEN_Q,
                }
            )
        }
    )
    try:
        AnswerGenerator(FakeStructuredLLMClient(payload())).generate(
            bad_query,
            validated(query, [financial]),
        )
    except AnswerGenerationInputError:
        pass
    else:
        raise VerificationError("Non-10-K query was accepted.")
    print("[PASS] 10-K-only enforcement")

    serialized_first = answer.model_dump(mode="json")
    serialized_second = answer.model_dump(mode="json")
    equal(serialized_first, serialized_second, "answer serialization")
    print("[PASS] Structured deterministic serialization")


def main() -> int:
    """Run answer-generator verification and return a process exit code."""
    try:
        run_tests()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("ANSWER GENERATOR VERIFICATION FAILED")
        return 1
    print("ANSWER GENERATOR VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
