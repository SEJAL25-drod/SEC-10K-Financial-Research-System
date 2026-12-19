"""
Processed Query Schema

Represents the structured output produced by the Query Processor.

The Query Processor converts a natural-language research question into
a validated representation containing:

    - original query
    - normalized search query
    - research intent
    - structured query metadata

This object is passed to downstream retrieval components.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas.evidence_requirements import EvidenceRequirements
from schemas.query_intent import QueryIntent
from schemas.query_metadata import QueryMetadata


class ProcessedQuery(BaseModel):
    """
    Structured representation of a processed research query.

    Attributes
    ----------
    original_query
        Exact user question before normalization.

    search_query
        Query text that will be used for semantic retrieval.

    intent
        High-level research intent determined by the Query Processor.

    metadata
        Structured entities and constraints extracted from the query.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    original_query: str = Field(
        min_length=1,
    )

    search_query: str = Field(
        min_length=1,
    )

    intent: QueryIntent

    metadata: QueryMetadata

    # Information needs of the original question; not evidence coverage.
    requirements: EvidenceRequirements | None = None

    @field_validator("original_query", "search_query", mode="before")
    @classmethod
    def validate_query_text(
        cls,
        value: object,
    ) -> str:
        """
        Validate and normalize query text.

        Surrounding whitespace is removed while preserving the
        actual wording and internal whitespace of the query.
        """

        if not isinstance(value, str):
            raise ValueError(
                "Query text must be a string."
            )

        value = value.strip()

        if not value:
            raise ValueError(
                "Query text cannot be empty."
            )

        return value