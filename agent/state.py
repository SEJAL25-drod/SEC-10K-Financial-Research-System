"""Typed shared state for the SEC 10-K research LangGraph workflow."""

from __future__ import annotations

from typing import TypedDict

from schemas.answer import GeneratedAnswer
from schemas.citation_validation import CitationValidationResult
from schemas.context_package import ContextPackage
from schemas.evidence_validation import ValidatedEvidencePackage
from schemas.processed_query import ProcessedQuery
from schemas.retrieval_partition_status import RetrievalPartitionStatus
from schemas.retrieval_result import RetrievalResult
from schemas.requirement_completeness import RequirementCompletenessResult

class ResearchAgentState(TypedDict, total=False):
    """State passed between thin orchestration nodes."""

    original_query: str
    processed_query: ProcessedQuery
    scope_supported: bool
    required_source: str | None
    scope_reason: str | None

    retrieval_results: list[RetrievalResult]

    retrieval_partition_statuses: tuple[
        RetrievalPartitionStatus,
        ...,
    ]

    reranked_results: list[RetrievalResult]

    context: ContextPackage
    validated_evidence: ValidatedEvidencePackage
    generated_answer: GeneratedAnswer
    citation_validation: CitationValidationResult
    numeric_validation_error: str | None
    requirement_completeness: RequirementCompletenessResult

    retry_count: int
    errors: tuple[str, ...]

    final_answer: str | None
    status: str