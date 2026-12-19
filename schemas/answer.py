"""Strongly typed schemas for evidence-grounded SEC 10-K answers."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.enums import FilingType
from schemas.query_intent import QueryIntent


class GroundingStatus(str, Enum):
    """Grounding outcome for a generated answer."""

    GROUNDED = "grounded"
    PARTIALLY_GROUNDED = "partially_grounded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class AnswerCitation(BaseModel):
    """Traceable reference to one validated evidence item."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_number: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    embedding_id: str = Field(min_length=1)
    ticker: str = Field(min_length=1)
    fiscal_year: int = Field(ge=1900)
    filing_type: FilingType
    source_file: str = Field(min_length=1)
    page_number: int | None = None
    section: str | None = None
    subsection: str | None = None

    @model_validator(mode="after")
    def validate_filing_type(self) -> "AnswerCitation":
        """Enforce SEC 10-K citation scope."""
        if self.filing_type != FilingType.TEN_K:
            raise ValueError("Answer citations must reference SEC 10-K evidence.")
        return self


class AnswerClaim(BaseModel):
    """One material answer claim and its evidence citations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_number: int = Field(ge=1)
    text: str = Field(min_length=1)
    citation_numbers: tuple[int, ...] = Field(min_length=1)


class GeneratedAnswer(BaseModel):
    """Structured, traceable answer generated only from validated evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_query: str = Field(min_length=1)
    answer_text: str = Field(min_length=1)
    intent: QueryIntent
    grounding_status: GroundingStatus
    insufficient_evidence: bool
    claims: tuple[AnswerClaim, ...] = Field(default_factory=tuple)
    citations: tuple[AnswerCitation, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def validate_answer(self) -> "GeneratedAnswer":
        """Validate ordering, citation references, and sufficiency state."""
        if tuple(claim.claim_number for claim in self.claims) != tuple(
            range(1, len(self.claims) + 1)
        ):
            raise ValueError("Claim numbers must be consecutive.")
        if tuple(citation.citation_number for citation in self.citations) != tuple(
            range(1, len(self.citations) + 1)
        ):
            raise ValueError("Citation numbers must be consecutive.")
        available = {citation.citation_number for citation in self.citations}
        for claim in self.claims:
            if not set(claim.citation_numbers).issubset(available):
                raise ValueError("A claim references a nonexistent citation.")
        if self.insufficient_evidence:
            if self.grounding_status != GroundingStatus.INSUFFICIENT_EVIDENCE:
                raise ValueError(
                    "Insufficient answers must use insufficient_evidence status."
                )
        elif self.grounding_status == GroundingStatus.INSUFFICIENT_EVIDENCE:
            raise ValueError(
                "Grounded answers cannot use insufficient_evidence status."
            )
        return self
