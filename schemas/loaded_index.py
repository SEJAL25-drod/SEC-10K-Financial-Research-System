"""
Loaded Index Schema

Represents a fully loaded FAISS vector index together with all metadata
required by the retrieval pipeline.

The FAISS loader returns one immutable LoadedIndex instance instead of
multiple independent objects.
"""

from __future__ import annotations

from typing import Any

import faiss
from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from schemas.index_metadata import IndexMetadata


class LoadedIndex(BaseModel):
    """
    Fully loaded vector index.

    Attributes
    ----------
    index
        Loaded FAISS index.

    embedding_metadata
        Metadata for every indexed vector.

    index_metadata
        Metadata describing the FAISS index.

    dimension
        Embedding dimension.

    vector_count
        Number of indexed vectors.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        frozen=True,
    )

    index: Any

    embedding_metadata: list[EmbeddingMetadataRecord]

    index_metadata: IndexMetadata

    dimension: int = Field(
        gt=0,
    )

    vector_count: int = Field(
        ge=0,
    )

    @model_validator(mode="after")
    def validate_loaded_index(self) -> "LoadedIndex":
        """
        Validate consistency of the loaded index.
        """

        if not isinstance(self.index, faiss.Index):
            raise ValueError(
                "Loaded index must be a FAISS index."
            )

        if int(self.index.d) != self.dimension:
            raise ValueError(
                "Dimension mismatch between metadata and FAISS index."
            )

        if int(self.index.ntotal) != self.vector_count:
            raise ValueError(
                "Vector count mismatch between metadata and FAISS index."
            )

        if len(self.embedding_metadata) != self.vector_count:
            raise ValueError(
                "Embedding metadata count does not match vector count."
            )

        return self