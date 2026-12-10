# Lightweight image serving BM25 search. The corpus is mounted at runtime:
#   docker build -t product-search .
#   docker run -p 8000:8000 -v "$(pwd)/data/processed:/app/data/processed" product-search
FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

ENV CORPUS_PATH=/app/data/processed/corpus.parquet \
    RETRIEVER=bm25
EXPOSE 8000
CMD ["uvicorn", "product_search.api:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
