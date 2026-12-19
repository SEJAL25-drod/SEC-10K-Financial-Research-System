"""
Embedding Metadata Record Schema

Represents one metadata record stored alongside the FAISS index.

FAISS stores only vectors. This schema stores the mapping between a
FAISS row and the original retrieval chunk.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class EmbeddingMetadataRecord(BaseModel):
    """
    Metadata associated with one vector inside the FAISS index.

    Attributes
    ----------
    faiss_row
        Row number inside the FAISS index.

    embedding_id
        Stable embedding identifier.

    chunk_id
        Original chunk identifier.

    ticker
        Company ticker.

    company_name
        Company name.

    fiscal_year
        Filing fiscal year.

    chunk_type
        Chunk type.

    section_key
        Canonical section key.

    section_name
        Human-readable section name.

    title
        Chunk title.

    content
        Chunk text.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    faiss_row: int = Field(
        ge=0,
    )

    embedding_id: str = Field(
        min_length=1,
    )

    chunk_id: str = Field(
        min_length=1,
    )

    ticker: str = Field(
        min_length=1,
    )

    company_name: str = Field(
        min_length=1,
    )

    fiscal_year: int = Field(
        gt=0,
    )

    chunk_type: str = Field(
        min_length=1,
    )

    section_key: str = Field(
        min_length=1,
    )

    section_name: str = Field(
        min_length=1,
    )

    title: str = Field(
        min_length=1,
    )

    content: str = Field(
        min_length=1,
    )

    #row_index: int | None = None
    #metric_name: str | None = None