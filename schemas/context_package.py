"""Validated evidence package schemas for downstream answer generation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.chunk import AnyChunk
from schemas.enums import ChunkType, FilingType
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata


class EvidenceItem(BaseModel):
    """One traceable piece of ranked SEC filing evidence.

    The complete chunk is retained so subtype-specific fields, metadata,
    provenance, table information, financial information, and cross-reference
    information remain serializable and available to downstream components.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    context_position: int = Field(ge=1)
    retrieval_rank: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    embedding_id: str = Field(min_length=1)
    score: float = Field(ge=-1.0, le=1.0)
    distance: float
    rerank_score: float | None = None
    chunk: AnyChunk
    content_truncated: bool = False
    original_content_characters: int = Field(ge=0)
    retained_content_characters: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_identity(self) -> "EvidenceItem":
        """Validate result-to-chunk identity and content statistics."""
        if self.chunk.chunk_id != self.chunk_id:
            raise ValueError("Evidence chunk_id does not match chunk.chunk_id.")
        if self.chunk.embedding_id != self.embedding_id:
            raise ValueError(
                "Evidence embedding_id does not match chunk.embedding_id."
            )
        if self.retained_content_characters != len(self.chunk.content):
            raise ValueError(
                "retained_content_characters does not match chunk content."
            )
        if self.retained_content_characters > self.original_content_characters:
            raise ValueError(
                "Retained content cannot exceed original content length."
            )
        return self


class ContextStatistics(BaseModel):
    """Deterministic summary of evidence retained in a context package."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_result_count: int = Field(ge=0)
    unique_result_count: int = Field(ge=0)
    evidence_count: int = Field(ge=0)
    total_content_characters: int = Field(ge=0)
    truncated_count: int = Field(ge=0)
    companies_represented: tuple[str, ...] = Field(default_factory=tuple)
    fiscal_years_represented: tuple[int, ...] = Field(default_factory=tuple)
    chunk_types_represented: tuple[ChunkType, ...] = Field(default_factory=tuple)
    sections_represented: tuple[str, ...] = Field(default_factory=tuple)


class ContextPackage(BaseModel):
    """Serializable structured evidence context for downstream validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_query: str = Field(min_length=1)
    search_query: str = Field(min_length=1)
    intent: QueryIntent
    query_metadata: QueryMetadata
    filing_type: FilingType
    evidence_items: tuple[EvidenceItem, ...] = Field(default_factory=tuple)
    statistics: ContextStatistics

    @model_validator(mode="after")
    def validate_package(self) -> "ContextPackage":
        """Validate package-level 10-K, ordering, and count invariants."""
        if self.filing_type != FilingType.TEN_K:
            raise ValueError("ContextPackage supports SEC 10-K evidence only.")
        if self.query_metadata.filing_type != FilingType.TEN_K:
            raise ValueError("Query metadata must remain SEC 10-K only.")
        expected_positions = tuple(range(1, len(self.evidence_items) + 1))
        actual_positions = tuple(
            item.context_position for item in self.evidence_items
        )
        if actual_positions != expected_positions:
            raise ValueError("Evidence context positions must be consecutive.")
        if self.statistics.evidence_count != len(self.evidence_items):
            raise ValueError("Evidence count does not match evidence_items.")
        return self
