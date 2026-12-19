"""
Metadata Filter Schema

Defines optional metadata constraints used to filter retrieval results
before reranking.
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

from schemas.enums import ChunkType


class MetadataFilter(BaseModel):
    """
    Optional metadata constraints for retrieval filtering.

    Attributes
    ----------
    ticker
        Company ticker to filter by.

    fiscal_year
        Fiscal year to filter by.

    chunk_type
        Retrieval chunk type to filter by.

    section_key
        SEC filing section key to filter by.

    section_name
        SEC filing section name to filter by.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    ticker: str | None = Field(
        default=None,
        min_length=1,
    )

    fiscal_year: int | None = Field(
        default=None,
        ge=1900,
    )

    chunk_type: ChunkType | None = None

    section_key: str | None = Field(
        default=None,
        min_length=1,
    )

    section_name: str | None = Field(
        default=None,
        min_length=1,
    )

    @field_validator(
        "ticker",
        "section_key",
        "section_name",
        mode="before",
    )
    @classmethod
    def normalize_strings(cls, value: str | None) -> str | None:
        """
        Normalize supported string filter values.

        Ticker values are converted to uppercase.
        Section values are stripped of surrounding whitespace.
        """

        if value is None:
            return None

        if not isinstance(value, str):
            return value

        value = value.strip()

        return value

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str | None) -> str | None:
        """
        Normalize ticker values to uppercase.
        """

        if value is None:
            return None

        return value.upper()