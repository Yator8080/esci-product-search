import pytest

from product_search.types import Product


@pytest.fixture
def products() -> list[Product]:
    rows = [
        ("p1", "Wireless Bluetooth Headphones", "wireless bluetooth headphones noise cancelling black"),
        ("p2", "Wired Earbuds", "wired earbuds 3.5mm jack white"),
        ("p3", "Running Shoes", "mens running shoes lightweight breathable blue"),
        ("p4", "Bluetooth Speaker", "portable bluetooth speaker waterproof"),
        ("p5", "Coffee Mug", "ceramic coffee mug 12 oz"),
    ]
    return [Product(pid, title, text) for pid, title, text in rows]
