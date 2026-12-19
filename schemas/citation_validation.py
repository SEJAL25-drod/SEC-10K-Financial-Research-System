"""Schemas for deterministic final citation validation."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, model_validator

from schemas.answer import GeneratedAnswer


class CitationIssueSeverity(str, Enum):
    """Severity assigned to a citation-validation issue."""

    ERROR = "error"
    WARNING = "warning"


class CitationIssueCode(str, Enum):
    """Controlled issue codes emitted by CitationValidator."""

    EMPTY_ANSWER = "empty_answer"
    QUERY_MISMATCH = "query_mismatch"
    INTENT_MISMATCH = "intent_mismatch"
    INSUFFICIENCY_STATE_MISMATCH = "insufficiency_state_mismatch"
    CLAIM_WITHOUT_CITATION = "claim_without_citation"
    UNKNOWN_CITATION_NUMBER = "unknown_citation_number"
    NON_CONSECUTIVE_CITATION_NUMBERS = "non_consecutive_citation_numbers"
    NON_CONSECUTIVE_CLAIM_NUMBERS = "non_consecutive_claim_numbers"
    DUPLICATE_CITATION_REFERENCE = "duplicate_citation_reference"
    DUPLICATE_CITATION_IDENTITY = "duplicate_citation_identity"
    UNKNOWN_EVIDENCE_CHUNK = "unknown_evidence_chunk"
    EMBEDDING_ID_MISMATCH = "embedding_id_mismatch"
    TICKER_MISMATCH = "ticker_mismatch"
    FISCAL_YEAR_MISMATCH = "fiscal_year_mismatch"
    FILING_TYPE_MISMATCH = "filing_type_mismatch"
    SOURCE_FILE_MISMATCH = "source_file_mismatch"
    PAGE_NUMBER_MISMATCH = "page_number_mismatch"
    SECTION_MISMATCH = "section_mismatch"
    SUBSECTION_MISMATCH = "subsection_mismatch"
    CITATION_OUTSIDE_QUERY_TICKERS = "citation_outside_query_tickers"
    CITATION_OUTSIDE_QUERY_YEARS = "citation_outside_query_years"
    MISSING_COMPANY_COVERAGE = "missing_company_coverage"
    MISSING_FISCAL_YEAR_COVERAGE = "missing_fiscal_year_coverage"
    MISSING_METRIC_COVERAGE = (
        "missing_metric_coverage"
    )
    REMOVED_EVIDENCE_REFERENCE = "removed_evidence_reference"
    EMPTY_VALIDATED_EVIDENCE = "empty_validated_evidence"


class CitationValidationIssue(BaseModel):
    """One deterministic citation error or warning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    severity: CitationIssueSeverity
    code: CitationIssueCode
    message: str = Field(min_length=1)
    claim_number: int | None = Field(default=None, ge=1)
    citation_number: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None


class CitationValidationResult(BaseModel):
    """Immutable final-gate result for a generated answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_valid: bool
    validated_answer: SkipValidation[GeneratedAnswer]
    errors: tuple[CitationValidationIssue, ...] = Field(default_factory=tuple)
    warnings: tuple[CitationValidationIssue, ...] = Field(default_factory=tuple)
    covered_tickers: tuple[str, ...] = Field(default_factory=tuple)
    covered_fiscal_years: tuple[int, ...] = Field(default_factory=tuple)
    validated_citation_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_result(self) -> "CitationValidationResult":
        """Validate result-level consistency."""
        if self.is_valid != (len(self.errors) == 0):
            raise ValueError("is_valid must reflect whether errors are empty.")
        if any(issue.severity != CitationIssueSeverity.ERROR for issue in self.errors):
            raise ValueError("errors may contain only ERROR issues.")
        if any(issue.severity != CitationIssueSeverity.WARNING for issue in self.warnings):
            raise ValueError("warnings may contain only WARNING issues.")
        return self
