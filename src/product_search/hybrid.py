"""Hybrid search: combine several retrievers with Reciprocal Rank Fusion (RRF).

RRF only uses ranks, not raw scores, so it can merge BM25 scores (unbounded) with
cosine similarities (-1..1) without any calibration:

    score(doc) = sum over retrievers of 1 / (k_rrf + rank_of_doc_in_that_retriever)
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Sequence

from product_search.types import Product, Retriever, SearchResult


class HybridRetriever:
    def __init__(
        self, retrievers: Sequence[Retriever], k_rrf: int = 60, candidates: int = 100
    ) -> None:
        if not retrievers:
            raise ValueError("need at least one retriever")
        self.retrievers = list(retrievers)
        self.k_rrf = k_rrf
        self.candidates = candidates
        self.name = "hybrid RRF (" + " + ".join(r.name for r in self.retrievers) + ")"

    def index(self, products: Sequence[Product]) -> None:
        for retriever in self.retrievers:
            retriever.index(products)

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        if k <= 0:
            return []
        fused: dict[str, float] = defaultdict(float)
        depth = max(k, self.candidates)
        for retriever in self.retrievers:
            for rank, result in enumerate(retriever.search(query, depth), start=1):
                fused[result.product_id] += 1.0 / (self.k_rrf + rank)
        top = heapq.nlargest(k, fused.items(), key=lambda item: item[1])
        return [SearchResult(pid, score) for pid, score in top]
