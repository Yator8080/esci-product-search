"""HTTP search service.

Run locally (after scripts/prepare_data.py):
    uvicorn product_search.api:app_from_env --factory --port 8000

Environment variables:
    CORPUS_PATH  path to corpus.parquet   (default data/processed/corpus.parquet)
    RETRIEVER    bm25 | dense | hybrid    (default bm25)
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Annotated

from fastapi import FastAPI, Query
from pydantic import BaseModel

from product_search.types import Product, Retriever


class Hit(BaseModel):
    product_id: str
    title: str
    score: float


class SearchResponse(BaseModel):
    query: str
    retriever: str
    took_ms: float
    results: list[Hit]


def create_app(retriever: Retriever, products: Sequence[Product]) -> FastAPI:
    """Build the app around an already-indexed retriever (easy to test)."""
    titles = {p.product_id: p.title for p in products}
    app = FastAPI(title="Product Search API", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "retriever": retriever.name, "products": len(titles)}

    @app.get("/search", response_model=SearchResponse)
    def search(
        q: Annotated[str, Query(min_length=1, max_length=200, description="search query")],
        k: Annotated[int, Query(ge=1, le=100, description="number of results")] = 10,
    ) -> SearchResponse:
        start = time.perf_counter()
        results = retriever.search(q, k=k)
        took_ms = (time.perf_counter() - start) * 1000.0
        return SearchResponse(
            query=q,
            retriever=retriever.name,
            took_ms=round(took_ms, 2),
            results=[
                Hit(product_id=r.product_id, title=titles.get(r.product_id, ""), score=r.score)
                for r in results
            ],
        )

    return app


def build_retriever(kind: str) -> Retriever:
    from product_search.bm25 import BM25Retriever

    if kind == "bm25":
        return BM25Retriever()
    from product_search.dense import DenseRetriever

    if kind == "dense":
        return DenseRetriever()
    if kind == "hybrid":
        from product_search.hybrid import HybridRetriever

        return HybridRetriever([BM25Retriever(), DenseRetriever()])
    raise ValueError(f"unknown RETRIEVER {kind!r}; expected bm25, dense or hybrid")


def app_from_env() -> FastAPI:
    from product_search.data import load_corpus

    products = load_corpus(os.environ.get("CORPUS_PATH", "data/processed/corpus.parquet"))
    retriever = build_retriever(os.environ.get("RETRIEVER", "bm25"))
    retriever.index(products)
    return create_app(retriever, products)
