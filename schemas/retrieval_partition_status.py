"""Structured availability status for one retrieval partition."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RetrievalPartitionStatus(BaseModel):
    """Record retrieval availability for one ticker/year branch."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    ticker: str | None = None
    fiscal_year: int | None = None

    candidate_count: int = Field(
        ge=0,
    )

    @property
    def is_available(self) -> bool:
        """Return whether the branch produced candidates."""
        return self.candidate_count > 0