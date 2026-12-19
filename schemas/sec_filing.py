"""
Root document model.

A Document represents one complete SEC 10-K filing.
It is the canonical representation used throughout
the Financial Research Agent.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from schemas.metadata import DocumentMetadata
from schemas.narrative import NarrativeBlock
from schemas.table import Table
from schemas.financial import FinancialStatement
from schemas.statistics import FilingStatistics
from schemas.section import Section


class Document(BaseModel):
    """
    Canonical representation of a single SEC 10-K filing.
    """

    metadata: DocumentMetadata

    sections: list[Section] = Field(
        default_factory=list
    )

    narrative_blocks: list[NarrativeBlock] = Field(
        default_factory=list
    )

    tables: list[Table] = Field(
        default_factory=list
    )

    financial_statements: list[FinancialStatement] = Field(
        default_factory=list
    )

    statistics: FilingStatistics = Field(
        default_factory=FilingStatistics
    )