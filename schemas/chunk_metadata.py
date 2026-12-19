"""
Chunk Metadata

Metadata attached to every retrieval chunk.

This metadata is used for

• metadata filtering
• reranking
• hybrid retrieval
• LangGraph routing
• citations
• debugging
"""

from __future__ import annotations

from pydantic import BaseModel
from pydantic import ConfigDict

from schemas.enums import FilingType
from schemas.enums import ChunkType


class ChunkMetadata(BaseModel):
    """
    Metadata associated with every retrieval chunk.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="ignore",
    )

    # ---------------------------------------------------------
    # Document Identity
    # ---------------------------------------------------------

    ticker: str

    company_name: str | None = None

    fiscal_year: int

    filing_type: FilingType

    # ---------------------------------------------------------
    # Chunk Identity
    # ---------------------------------------------------------

    chunk_type: ChunkType

    parent_document: str

    parent_id: str | None = None

    # ---------------------------------------------------------
    # Filing Location
    # ---------------------------------------------------------

    section_key: str

    section_name: str

    subsection: str | None = None

    page_number: int | None = None

    # ---------------------------------------------------------
    # Source Information
    # ---------------------------------------------------------

    source_type: str

    source_file: str

    # ---------------------------------------------------------
    # Table Metadata
    # ---------------------------------------------------------

    table_type: str | None = None

    table_subtype: str | None = None

    semantic_label: str | None = None

    row_index: int | None = None

    # ---------------------------------------------------------
    # Financial Metadata
    # ---------------------------------------------------------

    statement_type: str | None = None

    metric_name: str | None = None

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    word_count: int

    token_count: int