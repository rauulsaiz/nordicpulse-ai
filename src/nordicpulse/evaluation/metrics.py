"""Evaluation metrics: Hit Rate@k, MRR and numeric accuracy within a tolerance."""

from __future__ import annotations

import math
from typing import Hashable, Sequence, TypeVar

T = TypeVar("T", bound=Hashable)


def hit_rate_at_k(retrieved: Sequence[Sequence[T]], relevant: Sequence[set[T]],
                  k: int) -> float:
    """Fraction of queries with at least one relevant item in the top-k."""
    if not retrieved:
        return float("nan")
    hits = sum(any(r in rel for r in ret[:k]) for ret, rel in zip(retrieved, relevant))
    return hits / len(retrieved)


def reciprocal_rank(ret: Sequence[T], rel: set[T], k: int | None = None) -> float:
    for i, r in enumerate(ret[:k] if k else ret, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def mean_reciprocal_rank(retrieved: Sequence[Sequence[T]], relevant: Sequence[set[T]],
                         k: int | None = None) -> float:
    """Mean of 1/rank of the first relevant item per query (0 if none in the top-k)."""
    if not retrieved:
        return float("nan")
    return sum(reciprocal_rank(ret, rel, k) for ret, rel in zip(retrieved, relevant)) / len(
        retrieved)


def numeric_match(predicted: float | None, expected: float, rel_tol: float = 0.01,
                  abs_tol: float = 1e-9) -> bool:
    """True if predicted is within rel_tol (default 1 %) of expected."""
    if predicted is None or (isinstance(predicted, float) and math.isnan(predicted)):
        return False
    return math.isclose(predicted, expected, rel_tol=rel_tol, abs_tol=abs_tol)


def numeric_accuracy(predicted: Sequence[float | None], expected: Sequence[float],
                     rel_tol: float = 0.01) -> float:
    """Fraction of predictions within a relative tolerance of the ground truth."""
    if not expected:
        return float("nan")
    return sum(numeric_match(p, e, rel_tol) for p, e in zip(predicted, expected)) / len(
        expected)
