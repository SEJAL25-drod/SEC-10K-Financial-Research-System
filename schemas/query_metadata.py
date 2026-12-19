"""Structured metadata extracted from SEC 10-K research queries."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas.entity_scope import EntityScope
from schemas.enums import FilingType
from schemas.temporal_scope import TemporalScope, TemporalScopeType


class QueryMetadata(BaseModel):
    """Validated entities, temporal scope, and synthesis requirements."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tickers: tuple[str, ...] = Field(default_factory=tuple)
    fiscal_years: tuple[int, ...] = Field(default_factory=tuple)
    temporal_scope: TemporalScope = Field(default_factory=TemporalScope)
    filing_type: FilingType = Field(default=FilingType.TEN_K)
    is_comparison: bool = False
    is_cross_entity_synthesis: bool = False
    entity_scope: EntityScope = Field(default_factory=EntityScope)

    @field_validator("tickers", mode="before")
    @classmethod
    def normalize_tickers(cls, value: object) -> tuple[str, ...]:
        """Normalize unique uppercase ticker values in source order."""
        if value is None:
            return ()
        if isinstance(value, str):
            values = (value,)
        else:
            try:
                values = tuple(value)  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError("tickers must be a string or iterable of strings.") from exc
        normalized: list[str] = []
        for ticker in values:
            if not isinstance(ticker, str):
                raise ValueError("Every ticker must be a string.")
            ticker = ticker.strip().upper()
            if not ticker:
                raise ValueError("Ticker values cannot be empty.")
            if ticker not in normalized:
                normalized.append(ticker)
        return tuple(normalized)

    @field_validator("fiscal_years", mode="before")
    @classmethod
    def normalize_fiscal_years(cls, value: object) -> tuple[int, ...]:
        """Normalize unique fiscal years while preserving order."""
        if value is None:
            return ()
        if isinstance(value, int) and not isinstance(value, bool):
            values = (value,)
        else:
            try:
                values = tuple(value)  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError("fiscal_years must be an integer or iterable of integers.") from exc
        normalized: list[int] = []
        for year in values:
            if isinstance(year, bool) or not isinstance(year, int):
                raise ValueError("Every fiscal year must be an integer.")
            if year < 1900:
                raise ValueError("Fiscal years must be greater than or equal to 1900.")
            if year not in normalized:
                normalized.append(year)
        return tuple(normalized)

    @field_validator("filing_type")
    @classmethod
    def validate_filing_type(cls, value: FilingType) -> FilingType:
        """Enforce the current SEC 10-K-only corpus restriction."""
        if value != FilingType.TEN_K:
            raise ValueError("The current QA system supports 10-K filings only.")
        return value

    @field_validator("temporal_scope")
    @classmethod
    def validate_temporal_scope(cls, value: TemporalScope) -> TemporalScope:
        """Return the validated temporal scope."""
        if not isinstance(value, TemporalScope):
            raise ValueError("temporal_scope must be a TemporalScope.")
        return value
