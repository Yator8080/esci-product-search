"""Core data types shared by every retriever."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Product:
    """A searchable product.

    ``text`` is what retrievers index (title + brand + color + bullet points);
    ``title`` is what we show to the user.
    """

    product_id: str
    title: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    product_id: str
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Anything that can index products and answer a query with a ranked list."""

    name: str

    def index(self, products: Sequence[Product]) -> None: ...

    def search(self, query: str, k: int = 10) -> list[SearchResult]: ...
