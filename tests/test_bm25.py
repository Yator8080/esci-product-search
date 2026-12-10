import pytest

from product_search.bm25 import BM25Retriever
from product_search.tokenizer import tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Wireless-Headphones for KIDS") == ["wireless", "headphones", "kids"]
    assert tokenize("Größe Schuhe") == ["größe", "schuhe"]
    assert tokenize(None) == []


def test_best_match_ranks_first(products):
    bm25 = BM25Retriever()
    bm25.index(products)
    results = bm25.search("bluetooth headphones", k=3)
    assert results[0].product_id == "p1"
    # p4 matches only "bluetooth" so it should be second.
    assert results[1].product_id == "p4"
    assert results[0].score > results[1].score


def test_rare_terms_weigh_more_than_common_terms(products):
    bm25 = BM25Retriever()
    bm25.index(products)
    assert bm25._idf["mug"] > bm25._idf["bluetooth"]


def test_k_limits_results_and_unknown_terms_return_nothing(products):
    bm25 = BM25Retriever()
    bm25.index(products)
    assert len(bm25.search("bluetooth", k=1)) == 1
    assert bm25.search("zzzz-not-a-word", k=5) == []
    assert bm25.search("bluetooth", k=0) == []


def test_empty_index_returns_nothing():
    bm25 = BM25Retriever()
    bm25.index([])
    assert bm25.search("anything") == []


def test_invalid_parameters():
    with pytest.raises(ValueError):
        BM25Retriever(b=1.5)
