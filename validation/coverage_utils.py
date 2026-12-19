"""Availability-aware citation coverage helpers."""

from __future__ import annotations

from collections.abc import Iterable

from schemas.retrieval_partition_status import (
    RetrievalPartitionStatus,
)


def available_fiscal_years(
    partition_statuses: Iterable[
        RetrievalPartitionStatus
    ],
) -> frozenset[int]:
    """Return fiscal years containing at least one candidate."""
    return frozenset(
        int(status.fiscal_year)
        for status in partition_statuses
        if (
            status.fiscal_year is not None
            and status.candidate_count > 0
        )
    )


def unavailable_fiscal_years(
    partition_statuses: Iterable[
        RetrievalPartitionStatus
    ],
) -> frozenset[int]:
    """Return requested fiscal years with zero candidates."""
    return frozenset(
        int(status.fiscal_year)
        for status in partition_statuses
        if (
            status.fiscal_year is not None
            and status.candidate_count <= 0
        )
    )


def available_ticker_year_pairs(
    partition_statuses: Iterable[
        RetrievalPartitionStatus
    ],
) -> frozenset[
    tuple[
        str,
        int,
    ]
]:
    """Return ticker-year partitions containing candidates."""
    return frozenset(
        (
            status.ticker.strip().upper(),
            int(status.fiscal_year),
        )
        for status in partition_statuses
        if (
            status.ticker
            and status.fiscal_year is not None
            and status.candidate_count > 0
        )
    )