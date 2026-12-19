"""Structured output produced by retrieval routing."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from schemas.retrieval_partition_status import (
    RetrievalPartitionStatus,
)
from schemas.retrieval_result import RetrievalResult


class RoutedRetrieval(BaseModel):
    """Candidates plus availability status for every retrieval branch."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    results: tuple[
        RetrievalResult,
        ...,
    ]

    partition_statuses: tuple[
        RetrievalPartitionStatus,
        ...,
    ]