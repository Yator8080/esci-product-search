"""Semantic search with a pretrained sentence-embedding model (PyTorch).

Every product is encoded once into an L2-normalised vector; a query is encoded the
same way and scored against all products with a single matrix-vector product
(cosine similarity), then ``torch.topk`` picks the best k.

Exact (brute-force) search is fine for tens of thousands of products. At Amazon
scale you would swap this for an approximate nearest-neighbour index (FAISS, HNSW).
"""

from __future__ import annotations

from collections.abc import Sequence

from product_search.types import Product, SearchResult

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# For the Spanish ("es") or Japanese ("jp") locales use a multilingual model, e.g.
# "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2".


class DenseRetriever:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 128,
        device: str | None = None,
        max_chars: int = 512,
    ) -> None:
        # Imported lazily so the rest of the package works without torch installed.
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.max_chars = max_chars
        self.name = f"dense ({model_name.rsplit('/', 1)[-1]})"
        self._doc_ids: list[str] = []
        self._embeddings = None

    def index(self, products: Sequence[Product]) -> None:
        self._doc_ids = [p.product_id for p in products]
        self._embeddings = self.model.encode(
            [p.text[: self.max_chars] for p in products],
            batch_size=self.batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        import torch

        if self._embeddings is None:
            raise RuntimeError("call index() before search()")
        if k <= 0 or not self._doc_ids:
            return []
        query_emb = self.model.encode(
            query, convert_to_tensor=True, normalize_embeddings=True
        )
        scores = self._embeddings @ query_emb
        top = torch.topk(scores, k=min(k, scores.shape[0]))
        return [
            SearchResult(self._doc_ids[idx], score)
            for score, idx in zip(top.values.tolist(), top.indices.tolist(), strict=True)
        ]
