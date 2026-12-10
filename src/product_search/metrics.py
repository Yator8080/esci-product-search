"""Ranking metrics.

ESCI labels are mapped to graded relevance gains, following the KDD Cup 2022
convention: Exact=1.0, Substitute=0.1, Complement=0.01, Irrelevant=0.0.
Products that were never labelled for a query count as 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

ESCI_GAINS: dict[str, float] = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(rank + 2) for rank, g in enumerate(gains))


def ndcg_at_k(ranked_ids: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
    """Normalised DCG: 1.0 means the top-k is ordered as well as it possibly could be."""
    ideal = dcg(sorted(relevance.values(), reverse=True)[:k])
    if ideal == 0.0:
        return 0.0
    return dcg([relevance.get(pid, 0.0) for pid in ranked_ids[:k]]) / ideal


def reciprocal_rank(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant item within the top-k (0 if none)."""
    for rank, pid in enumerate(ranked_ids[:k], start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of relevant items that appear in the top-k."""
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked_ids[:k])) / len(relevant)
