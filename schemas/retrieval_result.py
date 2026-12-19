"""
Retrieval Result Schema

Represents one semantic search result returned by the Retriever.

A RetrievalResult wraps a retrieval chunk together with its search
metadata, including similarity score and ranking.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.chunk import AnyChunk


class RetrievalResult(BaseModel):
    """
    Represents one semantic retrieval result.

    Attributes
    ----------
    chunk
        Retrieved chunk.

    score
        Similarity score.

    rank
        Rank returned by FAISS.

    embedding_id
        Stable embedding identifier.

    distance
        Raw FAISS similarity value.
    """

    model_config = ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
    )

    chunk: AnyChunk

    embedding_id: Annotated[
        str,
        Field(
            min_length=1,
        ),
    ]

    score: Annotated[
        float,
        Field(
            ge=-1.0,
            le=1.0,
        ),
    ]

    distance: float

    rank: Annotated[
        int,
        Field(
            ge=1,
        ),
    ]

    @model_validator(mode="after")
    def validate_result(self) -> "RetrievalResult":
        """
        Validate retrieval result consistency.
        """

        if self.chunk.embedding_id != self.embedding_id:
            raise ValueError(
                "Embedding ID mismatch."
            )

        return self