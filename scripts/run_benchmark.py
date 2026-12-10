"""Index the benchmark corpus with each retriever, evaluate, and write results/RESULTS.md."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from product_search.bm25 import BM25Retriever
from product_search.data import load_benchmark
from product_search.evaluate import EvalResult, evaluate, to_markdown
from product_search.hybrid import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument(
        "--retrievers", nargs="+", default=["bm25", "dense", "hybrid"],
        choices=["bm25", "dense", "hybrid"],
    )
    parser.add_argument("--model", default=None, help="sentence-transformers model name")
    args = parser.parse_args()

    bench = load_benchmark(args.data)
    print(f"Benchmark: {bench.meta}")

    indexed = {}
    index_seconds = {}

    def build(name: str):
        if name in indexed:
            return indexed[name]
        if name == "bm25":
            retriever = BM25Retriever()
        else:
            from product_search.dense import DEFAULT_MODEL, DenseRetriever

            retriever = DenseRetriever(args.model or DEFAULT_MODEL)
        start = time.perf_counter()
        retriever.index(bench.products)
        index_seconds[retriever.name] = time.perf_counter() - start
        print(f"Indexed {len(bench.products):,} products with {retriever.name} "
              f"in {index_seconds[retriever.name]:.1f}s")
        indexed[name] = retriever
        return retriever

    results: list[EvalResult] = []
    for name in args.retrievers:
        if name == "hybrid":
            # Reuses the already-built BM25 and dense indexes; no re-indexing.
            retriever = HybridRetriever([build("bm25"), build("dense")])
        else:
            retriever = build(name)
        result = evaluate(retriever, bench)
        print(f"  {result}")
        results.append(result)

    args.out.mkdir(parents=True, exist_ok=True)
    table = to_markdown(results)
    m = bench.meta
    (args.out / "RESULTS.md").write_text(
        f"# Results\n\n"
        f"ESCI `{m['locale']}` {m['split']} split: {m['n_queries']} queries, "
        f"{m['n_products']:,} products ({m['distractors']:,} random distractors), seed {m['seed']}.\n\n"
        f"{table}\n\n"
        "Index build time (s): "
        + ", ".join(f"{k}: {v:.1f}" for k, v in index_seconds.items())
        + "\n",
        encoding="utf-8",
    )
    (args.out / "results.json").write_text(
        json.dumps({"meta": m, "results": [asdict(r) for r in results],
                    "index_seconds": index_seconds}, indent=2),
        encoding="utf-8",
    )
    print("\n" + table)


if __name__ == "__main__":
    main()
