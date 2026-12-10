"""Build the retrieval benchmark from the raw ESCI files and save it to data/processed/."""

from __future__ import annotations

import argparse
import time

from product_search.data import build_benchmark, save_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--locale", default="us", choices=["us", "es", "jp"])
    parser.add_argument("--max-queries", type=int, default=500)
    parser.add_argument("--distractors", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    start = time.perf_counter()
    bench = build_benchmark(
        args.raw,
        locale=args.locale,
        max_queries=args.max_queries,
        distractors=args.distractors,
        seed=args.seed,
    )
    save_benchmark(bench, args.out)
    print(f"Saved {bench.meta} to {args.out} in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
