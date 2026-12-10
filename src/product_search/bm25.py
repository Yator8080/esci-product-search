"""BM25 keyword search, implemented from scratch on an inverted index.

Data structures
---------------
* ``_postings``: term -> list of (doc_idx, term_frequency). This is the inverted
  index: to score a query we only touch documents that contain a query term,
  instead of scanning the whole corpus.
* ``_doc_len``: token count per document, for BM25's length normalisation.
* ``_idf``: precomputed inverse document frequency per term.

Complexity
----------
* index:  O(total tokens in corpus)
* search: O(sum of posting-list lengths for the query terms + D log k), where D is
  the number of matching documents; top-k uses a heap instead of a full sort.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from product_search.tokenizer import tokenize
from product_search.types import Product, SearchResult


class BM25Retriever:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("expected k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self._doc_ids: list[str] = []
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

    def __len__(self) -> int:
        return len(self._doc_ids)

    def index(self, products: Sequence[Product]) -> None:
        doc_ids: list[str] = []
        doc_len: list[int] = []
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for doc_idx, product in enumerate(products):
            tokens = tokenize(product.text)
            doc_ids.append(product.product_id)
            doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                postings[term].append((doc_idx, tf))

        n_docs = len(doc_ids)
        self._doc_ids = doc_ids
        self._doc_len = doc_len
        self._postings = dict(postings)
        self._avgdl = sum(doc_len) / n_docs if n_docs else 0.0
        # The "+1" inside the log (Lucene's variant) keeps idf positive even for
        # terms that appear in more than half of the documents.
        self._idf = {
            term: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self._postings.items()
        }

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        if k <= 0:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self._postings.get(term)
            if not plist:
                continue
            idf = self._idf[term]
            for doc_idx, tf in plist:
                norm = 1.0 - self.b + self.b * self._doc_len[doc_idx] / self._avgdl
                scores[doc_idx] += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)

        top = heapq.nlargest(k, scores.items(), key=lambda item: item[1])
        return [SearchResult(self._doc_ids[idx], score) for idx, score in top]
