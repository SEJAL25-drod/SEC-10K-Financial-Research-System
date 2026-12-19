"""
Universal Retrieval Chunk Models

Every chunk generated from a SEC filing is represented
using these models.

The embedding pipeline, vector database, retrieval engine,
LangGraph agents, and evaluation framework all operate
on these objects.

This schema is intentionally generic.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict

from schemas.chunk_metadata import ChunkMetadata
from schemas.common import Position
from schemas.common import Provenance


# ==========================================================
# Base Chunk
# ==========================================================


class Chunk(BaseModel):
    """
    Universal retrieval chunk.

    Every chunk type in the system inherits from this class.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="ignore",
    )

    # ---------------------------------------------------------
    # Identity
    # ---------------------------------------------------------

    chunk_id: str

    # ---------------------------------------------------------
    # Content
    # ---------------------------------------------------------

    title: str | None = None

    content: str

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    metadata: ChunkMetadata

    provenance: Provenance

    position: Position

    # ---------------------------------------------------------
    # Embedding
    # ---------------------------------------------------------

    embedding_id: str | None = None

    embedding_model: str | None = None

    # ---------------------------------------------------------
    # Retrieval
    # ---------------------------------------------------------

    score: float | None = None

    rerank_score: float | None = None


# ==========================================================
# Narrative Chunk
# ==========================================================


class NarrativeChunk(Chunk):

    pass


# ==========================================================
# Table Overview Chunk
# ==========================================================


class TableOverviewChunk(Chunk):

    pass


# ==========================================================
# Full Table Chunk
# ==========================================================


class TableFullChunk(Chunk):

    pass


# ==========================================================
# Table Row Chunk
# ==========================================================


class TableRowChunk(Chunk):
    """
    Represents one row of a table.

    Example

    iPhone Revenue

    2021 : 191973

    2020 : 137781
    """

    row_index: int


# ==========================================================
# Financial Metric Chunk
# ==========================================================


class FinancialChunk(Chunk):

    metric_name: str


# ==========================================================
# Summary Chunk
# ==========================================================


class SummaryChunk(Chunk):

    pass


# ==========================================================
# Cross Reference Chunk
# ==========================================================


class CrossReferenceChunk(Chunk):

    target_section: str


# ==========================================================
# Union Type
# ==========================================================

AnyChunk = (
    NarrativeChunk
    | TableOverviewChunk
    | TableFullChunk
    | TableRowChunk
    | FinancialChunk
    | SummaryChunk
    | CrossReferenceChunk
)