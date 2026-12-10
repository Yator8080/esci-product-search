# Product Search on Amazon Shopping Queries (ESCI)

Keyword, semantic and hybrid product search, evaluated offline on
[Amazon's Shopping Queries Dataset](https://github.com/amazon-science/esci-data)
and served through a small FastAPI service.

The question this project answers: **when a customer types a query, how well does
each search approach find the right product, and how much latency does it cost?**

## Results

<!-- Replace this table with the one from results/RESULTS.md after running the benchmark. -->

ESCI `us` test split, 500 queries, ~30k products (judged products + 20,000 random distractors).

| Retriever | nDCG@10 | MRR@10 | Recall@100 | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|
| BM25 (from scratch) | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| Dense (all-MiniLM-L6-v2) | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| Hybrid (RRF) | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |

**What I learned:** _(2–3 sentences in your own words once you have numbers: which
approach won, where keyword search beats semantic search and vice versa, and what the
latency/quality trade-off is.)_

## How it works

```
ESCI parquet ──► prepare_data.py ──► corpus.parquet + benchmark.json
                                          │
               ┌──────────────────────────┼──────────────────────────┐
               ▼                          ▼                          ▼
        BM25Retriever              DenseRetriever             HybridRetriever
   inverted index, written     sentence embeddings (PyTorch),  Reciprocal Rank Fusion
   from scratch                cosine similarity + top-k       of BM25 + dense
               └──────────────────────────┼──────────────────────────┘
                                          ▼
                     evaluate.py: nDCG@10, MRR@10, Recall@100, p50/p95 latency
                                          ▼
                     api.py: FastAPI  GET /search?q=...&k=10   (Docker)
```

* **Benchmark design.** ESCI gives ~20 labelled candidates per query (Exact,
  Substitute, Complement, Irrelevant). I pool the candidates of all sampled queries
  and add random distractor products, turning re-ranking into a harder *retrieval*
  task. Labels become graded gains (E=1.0, S=0.1, C=0.01, I=0) for nDCG, as in the
  KDD Cup 2022; MRR and recall count Exact matches only.
* **BM25** ([bm25.py](src/product_search/bm25.py)): an inverted index
  (term → postings list) so a query only touches documents containing its terms;
  top-k via a heap in O(D log k) instead of sorting all D matches.
* **Dense** ([dense.py](src/product_search/dense.py)): products and queries are
  embedded with a pretrained sentence-transformer and scored by cosine similarity
  with one matrix-vector product and `torch.topk`.
* **Hybrid** ([hybrid.py](src/product_search/hybrid.py)): Reciprocal Rank Fusion
  merges rankings without having to calibrate BM25 scores against cosine scores.
* All retrievers implement one `Retriever` interface
  ([types.py](src/product_search/types.py)), so the evaluator and the API work with
  any of them.

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dense,api,dev]"

pytest                                   # unit tests (no data needed)
python scripts/download_data.py          # ~1.1 GB into data/raw/
python scripts/prepare_data.py           # builds data/processed/
python scripts/run_benchmark.py          # writes results/RESULTS.md

uvicorn product_search.api:app_from_env --factory --port 8000
# open http://localhost:8000/docs  or  http://localhost:8000/search?q=wireless+earbuds
```

No GPU needed: the dense model is small and the benchmark runs on a laptop CPU
(embedding ~30k products takes a few minutes).

Docker (BM25 service, corpus mounted at runtime):

```bash
docker build -t product-search .
docker run -p 8000:8000 -v "$(pwd)/data/processed:/app/data/processed" product-search
```

## Project layout

```
src/product_search/   types, tokenizer, bm25, dense, hybrid, metrics, data, evaluate, api
scripts/              download_data, prepare_data, run_benchmark
tests/                unit tests for ranking, metrics, fusion, evaluation and the API
```

## Limitations and next steps

* Exact dense search is O(N) per query; at catalogue scale I would use an
  approximate nearest-neighbour index (FAISS / HNSW) and precompute embeddings offline.
* Fine-tune a cross-encoder re-ranker on the ESCI training split and re-rank the
  hybrid top-100.
* Spanish and Japanese locales with a multilingual embedding model.
* Online evaluation: offline nDCG is a proxy; production changes would be validated
  with A/B tests on click-through and conversion.

## Data and license

Code: MIT. Data: Shopping Queries Dataset, Apache-2.0, Reddy et al. 2022,
"Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search".
The data is downloaded by the scripts and is not stored in this repository.
