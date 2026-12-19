"""Shared temporal-resolution utilities for processed SEC queries."""

from __future__ import annotations

from schemas.processed_query import ProcessedQuery
from schemas.temporal_scope import TemporalScopeType


class TemporalResolutionError(ValueError):
    """Raised when processed-query temporal scope cannot be resolved."""


def resolve_requested_years(
    processed_query: ProcessedQuery,
) -> tuple[int, ...]:
    """
    Return the effective ordered fiscal years requested by a query.

    RANGE scopes are expanded inclusively. Other temporal scopes preserve
    the explicit fiscal years extracted by query processing.
    """
    if not isinstance(
        processed_query,
        ProcessedQuery,
    ):
        raise TypeError(
            "processed_query must be a ProcessedQuery instance."
        )

    metadata = processed_query.metadata

    if metadata is None:
        raise TemporalResolutionError(
            "ProcessedQuery metadata cannot be None."
        )

    scope = metadata.temporal_scope

    if scope is None:
        return _deduplicate_years(
            metadata.fiscal_years
        )

    if scope.scope_type != TemporalScopeType.RANGE:
        return _deduplicate_years(
            metadata.fiscal_years
        )

    if (
        scope.start_year is None
        or scope.end_year is None
    ):
        raise TemporalResolutionError(
            "Range temporal scope requires "
            "start_year and end_year."
        )

    start_year = min(
        scope.start_year,
        scope.end_year,
    )

    end_year = max(
        scope.start_year,
        scope.end_year,
    )

    return tuple(
        range(
            start_year,
            end_year + 1,
        )
    )


def _deduplicate_years(
    years: tuple[int, ...],
) -> tuple[int, ...]:
    """Return unique valid fiscal years while preserving input order."""
    resolved: list[int] = []
    seen: set[int] = set()

    for year in years:
        if (
            not isinstance(year, int)
            or isinstance(year, bool)
        ):
            raise TemporalResolutionError(
                "Fiscal years must be integers."
            )

        if year in seen:
            continue

        seen.add(year)
        resolved.append(year)

    return tuple(resolved)