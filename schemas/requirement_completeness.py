"""Schemas for deterministic requirement-completeness validation."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CompletenessStatus(str, Enum):
    """Answer completeness relative to evidence selected for generation."""

    FULLY_GROUNDED_COMPLETE = "fully_grounded_complete"
    PARTIALLY_GROUNDED = "partially_grounded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INCOMPLETE_AVAILABLE_EVIDENCE = "incomplete_available_evidence"


class CompletenessIssueCode(str, Enum):
    """Stable diagnostic codes emitted by RequirementCompletenessValidator."""

    MISSING_COMPANY = "missing_company"
    MISSING_FISCAL_YEAR = "missing_fiscal_year"
    MISSING_FINANCIAL_METRIC = "missing_financial_metric"
    MISSING_CALCULATION_COMPONENT = "missing_calculation_component"
    MISSING_EXPLANATION = "missing_explanation"
    MISSING_CATEGORY = "missing_category"
    MISSING_COMPANY_CATEGORY_MAPPING = "missing_company_category_mapping"
    MISSING_EVIDENCE_DISCLOSURE = "missing_evidence_disclosure"
    INCORRECT_GROUNDING_STATUS = "incorrect_grounding_status"
    AVAILABLE_EVIDENCE_OMITTED = "available_evidence_omitted"
    CITATION_VALIDATION_FAILED = "citation_validation_failed"


class RequirementCompletenessIssue(BaseModel):
    """One omitted or inconsistent answer requirement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: CompletenessIssueCode
    message: str = Field(min_length=1)
    requirement_id: str | None = None
    requirement_type: str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    metric_family: str | None = None
    category: str | None = None
    supported_by_available_evidence: bool = False


class RequirementCompletenessResult(BaseModel):
    """Deterministic completeness result kept separate from citation validity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: CompletenessStatus
    is_complete: bool
    citation_grounded: bool
    applicable_requirement_ids: tuple[str, ...] = Field(default_factory=tuple)
    evidence_supported_requirement_ids: tuple[str, ...] = Field(default_factory=tuple)
    answer_covered_requirement_ids: tuple[str, ...] = Field(default_factory=tuple)
    unsupported_requirement_ids: tuple[str, ...] = Field(default_factory=tuple)
    omitted_available_requirement_ids: tuple[str, ...] = Field(default_factory=tuple)
    errors: tuple[RequirementCompletenessIssue, ...] = Field(default_factory=tuple)
    warnings: tuple[RequirementCompletenessIssue, ...] = Field(default_factory=tuple)

    @property
    def is_publishable(self) -> bool:
        """Whether a validated answer may be shown, without calling it complete.

        Partial/insufficient answers are publishable only when citations are
        grounded, no evidence-supported requirement was omitted, and there are
        no hard validation errors. Unsupported requirements remain visible in
        the result and must be disclosed by the answer generator/validator.
        """
        return (
            self.status in {
                CompletenessStatus.FULLY_GROUNDED_COMPLETE,
                CompletenessStatus.PARTIALLY_GROUNDED,
                CompletenessStatus.INSUFFICIENT_EVIDENCE,
            }
            and self.citation_grounded
            and not self.errors
            and not self.omitted_available_requirement_ids
        )

    @model_validator(mode="after")
    def validate_sets(self) -> "RequirementCompletenessResult":
        applicable = set(self.applicable_requirement_ids)
        supported = set(self.evidence_supported_requirement_ids)
        covered = set(self.answer_covered_requirement_ids)
        unsupported = set(self.unsupported_requirement_ids)
        omitted = set(self.omitted_available_requirement_ids)
        if not supported <= applicable:
            raise ValueError("Supported requirements must be applicable.")
        if not covered <= supported:
            raise ValueError("Answer-covered requirements must be evidence-supported.")
        if unsupported != applicable - supported:
            raise ValueError("Unsupported requirements must equal applicable minus supported.")
        if omitted != supported - covered:
            raise ValueError("Omitted requirements must equal supported minus covered.")
        # Completeness is determined by the overall status, citation grounding,
        # and absence of hard validation errors. A partially grounded answer can
        # legitimately have warnings but no hard errors when limitations are
        # disclosed; in that case is_complete must remain False.
        expected_complete = (
            self.status == CompletenessStatus.FULLY_GROUNDED_COMPLETE
            and self.citation_grounded
            and not self.errors
        )
        if self.is_complete != expected_complete:
            raise ValueError(
                "is_complete must agree with fully-grounded status, "
                "citation grounding, and absence of errors."
            )
        return self
