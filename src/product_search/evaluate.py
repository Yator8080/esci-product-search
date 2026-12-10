"""Offline evaluation: quality (nDCG, MRR, recall) and latency for any retriever."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

import numpy as np

from product_search.data import Benchmark
from product_search.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from product_search.types import Retriever


@dataclass
class EvalResult:
    name: str
    n_queries: int
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_100: float
    latency_p50_ms: float
    latency_p95_ms: float


def evaluate(retriever: Retriever, bench: Benchmark, depth: int = 100) -> EvalResult:
    """Run every benchmark query through an already-indexed retriever."""
    if not bench.queries:
        raise ValueError("benchmark has no queries")
    ndcgs, rrs, recalls, latencies_ms = [], [], [], []
    for qid, query in bench.queries.items():
        start = time.perf_counter()
        results = retriever.search(query, k=depth)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

        ranked = [r.product_id for r in results]
        exact = bench.exact_matches(qid)
        ndcgs.append(ndcg_at_k(ranked, bench.qrels[qid], k=10))
        rrs.append(reciprocal_rank(ranked, exact, k=10))
        recalls.append(recall_at_k(ranked, exact, k=depth))

    return EvalResult(
        name=retriever.name,
        n_queries=len(bench.queries),
        ndcg_at_10=fmean(ndcgs),
        mrr_at_10=fmean(rrs),
        recall_at_100=fmean(recalls),
        latency_p50_ms=float(np.percentile(latencies_ms, 50)),
        latency_p95_ms=float(np.percentile(latencies_ms, 95)),
    )


def to_markdown(results: Sequence[EvalResult]) -> str:
    lines = [
        "| Retriever | nDCG@10 | MRR@10 | Recall@100 | p50 latency (ms) | p95 latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.ndcg_at_10:.3f} | {r.mrr_at_10:.3f} | {r.recall_at_100:.3f} "
            f"| {r.latency_p50_ms:.1f} | {r.latency_p95_ms:.1f} |"
        )
    return "\n".join(lines)
