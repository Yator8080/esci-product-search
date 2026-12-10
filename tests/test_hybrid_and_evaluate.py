import pytest

from product_search.bm25 import BM25Retriever
from product_search.data import Benchmark
from product_search.evaluate import evaluate, to_markdown
from product_search.hybrid import HybridRetriever
from product_search.types import SearchResult


class FixedRetriever:
    """Returns a fixed ranking regardless of the query."""

    def __init__(self, name, ids):
        self.name = name
        self.ids = ids

    def index(self, products):
        pass

    def search(self, query, k=10):
        return [SearchResult(pid, 1.0 / (i + 1)) for i, pid in enumerate(self.ids[:k])]


def test_rrf_rewards_documents_ranked_well_by_both():
    hybrid = HybridRetriever(
        [FixedRetriever("a", ["x", "shared", "y"]), FixedRetriever("b", ["z", "shared", "w"])]
    )
    assert hybrid.search("q", k=1)[0].product_id == "shared"


def test_hybrid_needs_a_retriever():
    with pytest.raises(ValueError):
        HybridRetriever([])


def test_evaluate_end_to_end(products):
    bench = Benchmark(
        products=products,
        queries={"q1": "bluetooth headphones", "q2": "coffee mug"},
        qrels={"q1": {"p1": 1.0, "p4": 0.1}, "q2": {"p5": 1.0}},
    )
    bm25 = BM25Retriever()
    bm25.index(bench.products)
    result = evaluate(bm25, bench)
    assert result.n_queries == 2
    assert result.mrr_at_10 == pytest.approx(1.0)
    assert result.ndcg_at_10 == pytest.approx(1.0)
    assert result.recall_at_100 == pytest.approx(1.0)
    assert result.latency_p95_ms >= result.latency_p50_ms >= 0
    assert "| bm25 |" in to_markdown([result])
