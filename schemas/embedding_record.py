"""
Embedding Record Schema

Represents one embedded retrieval chunk.

This schema separates retrieval chunks from their embedding vectors.
The embedding pipeline returns EmbeddingRecord objects, which are later
consumed by the FAISS index builder.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from schemas.chunk import AnyChunk


class EmbeddingRecord(BaseModel):
    """
    Represents one embedded retrieval chunk.

    Attributes
    ----------
    chunk
        Original retrieval chunk.

    embedding
        Normalized embedding vector.

    embedding_id
        Stable deterministic identifier.

    model_name
        SentenceTransformer model used.

    dimension
        Embedding vector dimension.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        frozen=True,
    )

    chunk: AnyChunk

    embedding: NDArray[np.float32]

    embedding_id: str = Field(
        min_length=1,
    )

    model_name: str = Field(
        min_length=1,
    )

    dimension: int = Field(
        gt=0,
    )

    def model_post_init(
        self,
        __context: Any,
    ) -> None:
        """
        Validate embedding after model creation.
        """

        if self.embedding.ndim != 1:
            raise ValueError(
                "Embedding must be a one-dimensional vector."
            )

        if self.embedding.shape[0] != self.dimension:
            raise ValueError(
                "Embedding dimension does not match metadata."
            )

        if not np.isfinite(self.embedding).all():
            raise ValueError(
                "Embedding contains NaN or infinite values."
            )