"""Schemas for deterministic SEC 10-K evidence validation."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, model_validator

from schemas.context_package import ContextPackage, EvidenceItem


class EvidenceIssueSeverity(str, Enum):
    """Severity assigned to an evidence-validation issue."""

    HARD = "hard"
    WARNING = "warning"


class EvidenceIssueCode(str, Enum):
    """Controlled diagnostic codes emitted by EvidenceValidator."""

    PACKAGE_FILING_TYPE_MISMATCH = "package_filing_type_mismatch"
    EVIDENCE_FILING_TYPE_MISMATCH = "evidence_filing_type_mismatch"
    TICKER_MISMATCH = "ticker_mismatch"
    FISCAL_YEAR_MISMATCH = "fiscal_year_mismatch"
    BROKEN_IDENTITY = "broken_identity"
    DUPLICATE_CHUNK_ID = "duplicate_chunk_id"
    DUPLICATE_EMBEDDING_ID = "duplicate_embedding_id"
    INVALID_CONTEXT_POSITION = "invalid_context_position"
    INVALID_RETRIEVAL_RANK = "invalid_retrieval_rank"
    INVALID_SCORE = "invalid_score"
    INVALID_RERANK_SCORE = "invalid_rerank_score"
    EMPTY_CONTENT = "empty_content"
    MISSING_REQUIRED_PROVENANCE = "missing_required_provenance"
    MISSING_OPTIONAL_PROVENANCE = "missing_optional_provenance"
    COMPARATIVE_YEARS_IN_CONTENT = "comparative_years_in_content"
    MISSING_REQUESTED_COMPANY = "missing_requested_company"
    MISSING_REQUESTED_YEAR = "missing_requested_year"
    LIMITED_CROSS_ENTITY_COVERAGE = "limited_cross_entity_coverage"


class EvidenceValidationIssue(BaseModel):
    """One deterministic hard failure or soft evidence diagnostic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    severity: EvidenceIssueSeverity
    code: EvidenceIssueCode
    message: str = Field(min_length=1)
    context_position: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None
    embedding_id: str | None = None


class EvidenceValidationReport(BaseModel):
    """Deterministic summary of evidence-validation outcomes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_evidence_count: int = Field(ge=0)
    valid_evidence_count: int = Field(ge=0)
    invalid_evidence_count: int = Field(ge=0)
    hard_failure_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    companies_represented: tuple[str, ...] = Field(default_factory=tuple)
    fiscal_years_represented: tuple[int, ...] = Field(default_factory=tuple)
    missing_requested_companies: tuple[str, ...] = Field(default_factory=tuple)
    missing_requested_years: tuple[int, ...] = Field(default_factory=tuple)
    issues: tuple[EvidenceValidationIssue, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def validate_counts(self) -> "EvidenceValidationReport":
        """Validate report count invariants."""
        if self.valid_evidence_count + self.invalid_evidence_count != self.total_evidence_count:
            raise ValueError("Valid and invalid evidence counts must equal total evidence count.")
        if self.hard_failure_count != sum(
            issue.severity == EvidenceIssueSeverity.HARD for issue in self.issues
        ):
            raise ValueError("hard_failure_count does not match issues.")
        if self.warning_count != sum(
            issue.severity == EvidenceIssueSeverity.WARNING for issue in self.issues
        ):
            raise ValueError("warning_count does not match issues.")
        return self


class ValidatedEvidencePackage(BaseModel):
    """Traceable evidence package with transparent validation outcomes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    context: SkipValidation[ContextPackage]
    valid_evidence_items: tuple[EvidenceItem, ...] = Field(default_factory=tuple)
    report: EvidenceValidationReport

    @model_validator(mode="after")
    def validate_package(self) -> "ValidatedEvidencePackage":
        """Validate valid-evidence and report consistency."""
        if len(self.valid_evidence_items) != self.report.valid_evidence_count:
            raise ValueError("Valid evidence count does not match valid_evidence_items.")
        return self
