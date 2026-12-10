import math

import pytest

from product_search.metrics import dcg, ndcg_at_k, recall_at_k, reciprocal_rank


def test_dcg_discounts_by_log_rank():
    assert dcg([1.0, 1.0]) == pytest.approx(1.0 + 1.0 / math.log2(3))


def test_ndcg_is_one_for_ideal_order_and_lower_otherwise():
    rel = {"a": 1.0, "b": 0.1, "c": 0.0}
    assert ndcg_at_k(["a", "b", "c"], rel, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "b", "a"], rel, k=3) < 1.0


def test_ndcg_counts_unjudged_docs_as_zero():
    assert ndcg_at_k(["x", "a"], {"a": 1.0}, k=2) == pytest.approx(1.0 / math.log2(3))


def test_ndcg_without_relevant_docs_is_zero():
    assert ndcg_at_k(["a"], {"a": 0.0}, k=10) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "y", "a"], {"a"}, k=10) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "a"], {"a"}, k=2) == 0.0


def test_recall():
    assert recall_at_k(["a", "x", "b"], {"a", "b", "c", "d"}, k=3) == pytest.approx(0.5)
    assert recall_at_k(["a"], set(), k=3) == 0.0
