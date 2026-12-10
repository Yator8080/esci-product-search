"""Load Amazon's Shopping Queries (ESCI) dataset and turn it into a search benchmark.

ESCI ships as a *re-ranking* dataset: each query comes with ~20 labelled
candidate products. We turn it into a harder *retrieval* task: all labelled
products of the sampled queries are pooled into one corpus, plus random
"distractor" products from the same locale, and every retriever must find the
right products for each query in that whole corpus.

Dataset: https://github.com/amazon-science/esci-data (Apache-2.0)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from product_search.metrics import ESCI_GAINS
from product_search.types import Product

EXAMPLES_FILE = "shopping_queries_dataset_examples.parquet"
PRODUCTS_FILE = "shopping_queries_dataset_products.parquet"
LOCALES = ("us", "es", "jp")

CORPUS_FILE = "corpus.parquet"
BENCHMARK_FILE = "benchmark.json"


@dataclass
class Benchmark:
    products: list[Product]
    queries: dict[str, str]  # query_id -> query text
    qrels: dict[str, dict[str, float]]  # query_id -> {product_id: gain}
    meta: dict = field(default_factory=dict)

    def exact_matches(self, query_id: str) -> set[str]:
        return {pid for pid, gain in self.qrels[query_id].items() if gain >= ESCI_GAINS["E"]}


def _clean(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def product_text(row: pd.Series, max_bullet_chars: int = 500) -> str:
    """The text we index: title, brand, colour and the start of the bullet points."""
    parts = [
        _clean(row.get("product_title")),
        _clean(row.get("product_brand")),
        _clean(row.get("product_color")),
        _clean(row.get("product_bullet_point"))[:max_bullet_chars],
    ]
    return " ".join(p for p in parts if p)


def build_benchmark(
    raw_dir: str | Path,
    locale: str = "us",
    split: str = "test",
    max_queries: int = 500,
    distractors: int = 20_000,
    seed: int = 42,
) -> Benchmark:
    if locale not in LOCALES:
        raise ValueError(f"locale must be one of {LOCALES}")
    raw_dir = Path(raw_dir)

    # Push the locale filter down into the parquet reader: the products file is
    # ~1 GB, so we avoid loading the other locales into memory at all.
    examples = pd.read_parquet(
        raw_dir / EXAMPLES_FILE,
        columns=["query_id", "query", "product_id", "esci_label", "small_version", "split"],
        filters=[("product_locale", "==", locale)],
    )
    examples = examples[(examples["small_version"] == 1) & (examples["split"] == split)]

    # Keep only queries with at least one Exact match, so MRR/recall are defined.
    has_exact = examples.groupby("query_id")["esci_label"].agg(lambda s: (s == "E").any())
    query_ids = has_exact[has_exact].index.to_series()
    if max_queries and len(query_ids) > max_queries:
        query_ids = query_ids.sample(max_queries, random_state=seed)
    examples = examples[examples["query_id"].isin(set(query_ids))]

    products = pd.read_parquet(
        raw_dir / PRODUCTS_FILE,
        columns=[
            "product_id",
            "product_title",
            "product_brand",
            "product_color",
            "product_bullet_point",
        ],
        filters=[("product_locale", "==", locale)],
    ).drop_duplicates("product_id")

    judged_ids = set(examples["product_id"])
    is_judged = products["product_id"].isin(judged_ids)
    corpus = products[is_judged]
    pool = products[~is_judged]
    if distractors > 0 and len(pool) > 0:
        corpus = pd.concat([corpus, pool.sample(min(distractors, len(pool)), random_state=seed)])

    product_list = [
        Product(product_id=row["product_id"], title=_clean(row["product_title"]), text=product_text(row))
        for _, row in corpus.iterrows()
    ]

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, float]] = {}
    for row in examples.itertuples(index=False):
        qid = str(row.query_id)
        queries[qid] = row.query
        qrels.setdefault(qid, {})[row.product_id] = ESCI_GAINS[row.esci_label]

    meta = {
        "locale": locale,
        "split": split,
        "n_queries": len(queries),
        "n_products": len(product_list),
        "distractors": distractors,
        "seed": seed,
    }
    return Benchmark(products=product_list, queries=queries, qrels=qrels, meta=meta)


def save_benchmark(bench: Benchmark, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [(p.product_id, p.title, p.text) for p in bench.products],
        columns=["product_id", "title", "text"],
    ).to_parquet(out_dir / CORPUS_FILE, index=False)
    (out_dir / BENCHMARK_FILE).write_text(
        json.dumps({"meta": bench.meta, "queries": bench.queries, "qrels": bench.qrels}),
        encoding="utf-8",
    )


def load_corpus(path: str | Path) -> list[Product]:
    df = pd.read_parquet(path)
    return [Product(r.product_id, r.title, r.text) for r in df.itertuples(index=False)]


def load_benchmark(processed_dir: str | Path) -> Benchmark:
    processed_dir = Path(processed_dir)
    data = json.loads((processed_dir / BENCHMARK_FILE).read_text(encoding="utf-8"))
    return Benchmark(
        products=load_corpus(processed_dir / CORPUS_FILE),
        queries=data["queries"],
        qrels=data["qrels"],
        meta=data["meta"],
    )
