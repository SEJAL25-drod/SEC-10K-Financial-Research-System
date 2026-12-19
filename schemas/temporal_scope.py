"""Temporal scope models for SEC 10-K research queries."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TemporalScopeType(str, Enum):
    """Supported temporal interpretations for a research query."""

    UNSPECIFIED = "unspecified"
    SPECIFIC_YEAR = "specific_year"
    MULTIPLE_YEARS = "multiple_years"
    RANGE = "range"
    OVER_TIME = "over_time"
    RECENT = "recent"
    HISTORICAL = "historical"


class TemporalScope(BaseModel):
    """Validated temporal scope associated with a research query."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scope_type: TemporalScopeType = TemporalScopeType.UNSPECIFIED
    start_year: int | None = Field(default=None, ge=1900)
    end_year: int | None = Field(default=None, ge=1900)

    @model_validator(mode="after")
    def validate_scope(self) -> "TemporalScope":
        """Validate temporal scope consistency."""
        if self.scope_type == TemporalScopeType.RANGE:
            if self.start_year is None or self.end_year is None:
                raise ValueError("Range temporal scope requires start_year and end_year.")
            if self.start_year > self.end_year:
                raise ValueError("Temporal range start_year cannot exceed end_year.")
        elif self.start_year is not None or self.end_year is not None:
            raise ValueError("start_year and end_year are only valid for range scope.")
        return self
