"""
Chunk Collection

Represents every retrieval chunk generated from one SEC filing.

This object is the output of the Chunking Layer.

Everything after chunking (Embedding, Retrieval,
LangGraph, Evaluation) operates on this object.
"""

from __future__ import annotations

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from schemas.chunk import (
    NarrativeChunk,
    TableOverviewChunk,
    TableFullChunk,
    TableRowChunk,
    FinancialChunk,
    SummaryChunk,
    CrossReferenceChunk,
    AnyChunk,
)

from schemas.metadata import DocumentMetadata


class ChunkCollection(BaseModel):
    """
    Complete retrieval representation of one filing.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="ignore",
    )

    # ---------------------------------------------------------
    # Document Metadata
    # ---------------------------------------------------------

    metadata: DocumentMetadata

    # ---------------------------------------------------------
    # Narrative
    # ---------------------------------------------------------

    narrative_chunks: list[NarrativeChunk] = Field(
        default_factory=list
    )

    # ---------------------------------------------------------
    # Tables
    # ---------------------------------------------------------

    table_overview_chunks: list[
        TableOverviewChunk
    ] = Field(
        default_factory=list
    )

    table_full_chunks: list[
        TableFullChunk
    ] = Field(
        default_factory=list
    )

    table_row_chunks: list[
        TableRowChunk
    ] = Field(
        default_factory=list
    )

    # ---------------------------------------------------------
    # Financial
    # ---------------------------------------------------------

    financial_chunks: list[
        FinancialChunk
    ] = Field(
        default_factory=list
    )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    summary_chunks: list[
        SummaryChunk
    ] = Field(
        default_factory=list
    )

    # ---------------------------------------------------------
    # Cross References
    # ---------------------------------------------------------

    cross_reference_chunks: list[
        CrossReferenceChunk
    ] = Field(
        default_factory=list
    )

    # =========================================================
    # Convenience
    # =========================================================

    @property
    def all_chunks(self) -> list[AnyChunk]:
        """
        Returns every chunk.
        """

        return (

            self.narrative_chunks

            + self.table_overview_chunks

            + self.table_full_chunks

            + self.table_row_chunks

            + self.financial_chunks

            + self.summary_chunks

            + self.cross_reference_chunks

        )

    @property
    def total_chunks(self) -> int:

        return len(self.all_chunks)

    @property
    def total_narrative_chunks(self) -> int:

        return len(
            self.narrative_chunks
        )

    @property
    def total_table_chunks(self) -> int:

        return (

            len(self.table_overview_chunks)

            + len(self.table_full_chunks)

            + len(self.table_row_chunks)

        )

    @property
    def total_financial_chunks(self) -> int:

        return len(
            self.financial_chunks
        )

    @property
    def total_summary_chunks(self) -> int:

        return len(
            self.summary_chunks
        )

    @property
    def total_cross_reference_chunks(self) -> int:

        return len(
            self.cross_reference_chunks
        )