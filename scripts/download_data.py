"""Download the ESCI parquet files (~50 MB + ~1.1 GB) into data/raw/."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/amazon-science/esci-data/raw/main/shopping_queries_dataset/"
FILES = (
    "shopping_queries_dataset_examples.parquet",
    "shopping_queries_dataset_products.parquet",
)


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / total:6.1%} of {total / 1e6:,.0f} MB", end="")
    print()
    shutil.move(tmp, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = args.out / name
        if dest.exists():
            print(f"  {name}: already downloaded")
            continue
        download(BASE_URL + name, dest)


if __name__ == "__main__":
    main()
