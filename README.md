# Product Search on Amazon Shopping Queries (ESCI)

Keyword, semantic and hybrid product search, evaluated offline on
[Amazon's Shopping Queries Dataset](https://github.com/amazon-science/esci-data)
and served through a small FastAPI service.

The question this project answers: **when a customer types a query, how well does
each search approach find the right product, and how much latency does it cost?**

## Results

ESCI `us` test split: 500 queries, 29,935 products (judged products + 20,000 random
distractors), seed 42. Run on a laptop CPU. Full output: [results/RESULTS.md](results/RESULTS.md).

| Retriever | nDCG@10 | MRR@10 | Recall@100 | p50 latency (ms) | p95 latency (ms) | Index build |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (from scratch) | 0.486 | 0.633 | 0.757 | 0.7 | 3.8 | 1.3 s |
| Dense (all-MiniLM-L6-v2) | 0.474 | 0.604 | 0.780 | 11.6 | 14.3 | 15 min |
| **Hybrid (RRF)** | **0.514** | **0.661** | **0.820** | 13.9 | 20.0 | (reuses both) |

**What I learned**

* **Hybrid search wins on every quality metric.** Compared with BM25 alone, nDCG@10
  improves by 5.8% (0.486 → 0.514) and Recall@100 rises from 0.757 to 0.820, so 82% of
  exact-match products are found in the top 100.
* **Semantic search alone did not beat keyword search at the top of the ranking.**
  Product queries are full of brands, model numbers and sizes, where exact term matching
  is strong, and the embedding model is general-purpose rather than trained on products.
  But dense search retrieves *more* relevant products overall (higher Recall@100): the
  two methods find different products, which is why fusing them helps.
* **Quality costs latency and compute.** BM25 answers in under 1 ms; hybrid needs ~14 ms
  (20 ms p95), still fine for interactive search. Embedding the catalogue took 15 minutes
  on CPU against 1.3 s for BM25; in production, embeddings would be computed offline on
  GPUs and served from an approximate nearest-neighbour index.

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
(embedding ~30k products took about 15 minutes; BM25 indexes them in about a second).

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
