# Results

ESCI `us` test split: 500 queries, 29,935 products (20,000 random distractors), seed 42.

| Retriever | nDCG@10 | MRR@10 | Recall@100 | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.486 | 0.633 | 0.757 | 0.7 | 3.8 |
| dense (all-MiniLM-L6-v2) | 0.474 | 0.604 | 0.780 | 11.6 | 14.3 |
| hybrid RRF (bm25 + dense (all-MiniLM-L6-v2)) | 0.514 | 0.661 | 0.820 | 13.9 | 20.0 |

Index build time (s): bm25: 1.3, dense (all-MiniLM-L6-v2): 906.1
