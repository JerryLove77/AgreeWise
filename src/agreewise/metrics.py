"""Ranking metrics with binary relevance.

A ranking is a list of passage positions, best first, covering every passage of the
policy. `relevant` is the collection of relevant passage positions; it must not be empty,
because these metrics are undefined for unanswerable questions (those are evaluated
separately, with the "not found" decision).
"""

from __future__ import annotations

import math
from typing import Collection, Sequence


def _check(relevant: Collection[int]) -> set[int]:
    if not relevant:
        raise ValueError("ranking metrics need at least one relevant passage")
    return set(relevant)


def reciprocal_rank(ranking: Sequence[int], relevant: Collection[int]) -> float:
    """1 / (rank of the first relevant passage), or 0 if none is ranked."""
    rel = _check(relevant)
    for position, doc in enumerate(ranking, start=1):
        if doc in rel:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranking: Sequence[int], relevant: Collection[int], k: int = 10) -> float:
    """Normalised discounted cumulative gain of the top k, with gain 1 per relevant passage."""
    rel = _check(relevant)
    dcg = sum(1.0 / math.log2(i + 1) for i, doc in enumerate(ranking[:k], start=1) if doc in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal


def recall_at_k(ranking: Sequence[int], relevant: Collection[int], k: int = 5) -> float:
    """Fraction of the relevant passages that appear in the top k."""
    rel = _check(relevant)
    return len(rel.intersection(ranking[:k])) / len(rel)


def precision_recall_f1(predicted: Sequence[bool], actual: Sequence[bool]) -> tuple[float, float, float]:
    """Precision, recall and F1 of a binary decision (True = positive class); 0.0 when undefined."""
    if len(predicted) != len(actual):
        raise ValueError("predicted and actual must have the same length")
    tp = sum(p and a for p, a in zip(predicted, actual))
    fp = sum(p and not a for p, a in zip(predicted, actual))
    fn = sum(a and not p for p, a in zip(predicted, actual))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
