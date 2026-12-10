import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from product_search.api import create_app  # noqa: E402
from product_search.bm25 import BM25Retriever  # noqa: E402


@pytest.fixture
def client(products):
    bm25 = BM25Retriever()
    bm25.index(products)
    return TestClient(create_app(bm25, products))


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "retriever": "bm25", "products": 5}


def test_search_returns_titles_and_scores(client):
    response = client.get("/search", params={"q": "bluetooth headphones", "k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["retriever"] == "bm25"
    assert [hit["product_id"] for hit in body["results"]] == ["p1", "p4"]
    assert body["results"][0]["title"] == "Wireless Bluetooth Headphones"


@pytest.mark.parametrize("params", [{"q": ""}, {"q": "mug", "k": 0}, {"q": "mug", "k": 101}, {}])
def test_rejects_invalid_input(client, params):
    assert client.get("/search", params=params).status_code == 422
