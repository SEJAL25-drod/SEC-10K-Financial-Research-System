"""
Metadata models for SEC filings.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from schemas.enums import FilingType


class DocumentMetadata(BaseModel):
    """
    Metadata describing a single SEC filing.
    """

    model_config = ConfigDict(
        extra="ignore",
        validate_assignment=True,
        frozen=False,
    )

    ticker: str = Field(
        ...,
        description="Company ticker."
    )

    company_name: Optional[str] = Field(
        default=None,
        description="Registered company name."
    )

    cik: Optional[str] = Field(
        default=None,
        description="Central Index Key."
    )

    accession_number: Optional[str] = Field(
        default=None
    )

    filing_type: FilingType

    filing_date: Optional[date] = None

    fiscal_year: int

    source_file: Optional[str] = None

    sector: Optional[str] = None

    industry: Optional[str] = None

    extraction_timestamp: Optional[str] = None