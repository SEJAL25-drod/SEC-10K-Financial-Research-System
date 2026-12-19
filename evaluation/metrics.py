"""Deterministic metrics for query, retrieval, grounding, and attribution."""

from __future__ import annotations

import math
from collections.abc import Sequence


def exact_set_match(actual: Sequence[object], expected: Sequence[object]) -> float:
    """Return 1 when two collections contain the same unique values."""
    return float(set(actual) == set(expected))


def hit_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Return whether at least one relevant item appears in the first k."""
    if k <= 0:
        raise ValueError("k must be positive.")
    relevant_set = set(relevant)
    return float(any(item in relevant_set for item in retrieved[:k]))


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Calculate precision over the available first-k retrieval positions."""
    if k <= 0:
        raise ValueError("k must be positive.")
    observed = tuple(retrieved[:k])
    if not observed:
        return 0.0
    relevant_set = set(relevant)
    return sum(item in relevant_set for item in observed) / len(observed)


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Calculate recall over explicitly supplied relevant evidence IDs."""
    if k <= 0:
        raise ValueError("k must be positive.")
    relevant_set = set(relevant)
    if not relevant_set:
        raise ValueError("Recall requires non-empty relevant ground truth.")
    return len(set(retrieved[:k]).intersection(relevant_set)) / len(relevant_set)


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """Return reciprocal rank of the first relevant evidence item."""
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Calculate binary nDCG at k from explicit relevant evidence IDs."""
    if k <= 0:
        raise ValueError("k must be positive.")
    relevant_set = set(relevant)
    if not relevant_set:
        raise ValueError("nDCG requires non-empty relevant ground truth.")
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
        if item in relevant_set
    )
    ideal_count = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def safe_mean(values: Sequence[float]) -> float | None:
    """Return a mean only when at least one measured value exists."""
    return sum(values) / len(values) if values else None
