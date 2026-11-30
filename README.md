# findex

[![CI](https://github.com/eva-maker/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/eva-maker/findex/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![coverage 96%](https://img.shields.io/badge/coverage-96%25-brightgreen)
![types: pyright strict](https://img.shields.io/badge/types-pyright%20strict-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A search engine built from scratch in Python:** an async web crawler, a parallel inverted-index builder,
BM25 ranking with a boolean query language, semantic and hybrid search, and a FastAPI service with a web UI,
deployed in Docker.

**Live demo:** https://findex-4f0r.onrender.com (web UI at `/`, interactive API docs at `/docs`).
The free Render instance sleeps after 15 minutes of inactivity, so the first request can take up to ~50 s.

![Searching in findex](docs/demo.gif)

## Features

- **Full-text search** over an own inverted index: BM25 and TF-IDF ranking, highlighted snippets, pagination.
- **Query language** with a recursive-descent parser: `AND` / `OR` / `NOT`, parentheses, `"exact phrases"`.
- **Semantic and hybrid search:** MiniLM sentence embeddings (ONNX, no PyTorch), merged with BM25 by
  Reciprocal Rank Fusion.
- **REST API** on FastAPI with Pydantic validation, OpenAPI docs, request ids, health check, and a
  server-rendered Jinja2 UI.
- **Async crawler** on asyncio + httpx: respects `robots.txt`, per-host rate limits, retries with exponential
  backoff and `Retry-After`, streams pages to JSONL.
- **Parallel indexing** with process / thread executors, benchmarked with and without the GIL.
- **CLI** (`findex index | search | embed | stats | crawl | serve`) built with Typer and Rich.

## Engineering highlights

| | |
|---|---|
| **Profiling-driven optimization** | cProfile showed 96% of time in snippet building; caching token arrays in NumPy made the search page **1286 ms → 2.8 ms** and throughput **7 → 286 RPS** (p95 12.6 s → 235 ms). [Details](docs/performance.md) |
| **Concurrency, measured** | Processes give 1.8× on 4 cores, threads 0.87× under the GIL and 2.6× on free-threaded 3.13t; the async crawler goes from 11 to 79 pages/s at concurrency 20. [Details](docs/concurrency.md) |
| **Search quality, evaluated** | precision@5 on labelled queries: semantic search wins on paraphrased queries (0.28 vs 0.16), BM25 is as good on keyword queries. [Details](docs/search-quality.md) |
| **Quality gates** | 425 tests (unit, property-based with Hypothesis, API, CLI, crawler with `httpx.MockTransport`), 96% coverage, `pyright --strict`, ruff, benchmarks in CI. |

## Tech stack

Python 3.14 · FastAPI · Pydantic / pydantic-settings · Uvicorn · Jinja2 · asyncio · httpx · NumPy ·
fastembed (ONNX) · Typer · Rich · pytest · Hypothesis · pytest-benchmark · pyright · ruff · uv · Docker ·
GitHub Actions · Render

## Quickstart

### Docker

```bash
docker build -t findex .
docker run --rm -p 8000:8000 findex
```

Open http://localhost:8000. The image builds the index from `sample_corpus/` (11 short public-domain texts)
during the build.

### Local (with [uv](https://docs.astral.sh/uv/))

```bash
uv sync
uv run findex index sample_corpus --out index.bin
uv run findex search index.bin '"chess" OR computer' -k 5
INDEX_PATH=index.bin CORPUS_DIR=sample_corpus uv run findex serve --port 8000
```

Semantic search (downloads a ~90 MB model once):

```bash
uv run findex embed index.bin --corpus sample_corpus --out embeddings.npz
uv run findex search index.bin "machines that think" --mode semantic
```

## API

| Method & path | Description |
|---|---|
| `GET /search?q=&k=&page=&scorer=&mode=` | Search. `k` 1–100, `scorer` = `bm25` \| `tfidf`, `mode` = `keyword` \| `semantic` \| `hybrid`. Invalid parameters → 422, bad query syntax → 400 |
| `GET /docs/{doc_id}` | Full document text; unknown id → 404 |
| `GET /stats` | Index statistics and uptime |
| `GET /health` | `{"status": "ok"}`, or 503 while the index is not loaded |
| `GET /`, `GET /doc/{doc_id}` | Web UI |

```bash
curl "https://findex-4f0r.onrender.com/search?q=chess&k=3"
```

Configuration is read from environment variables (or `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `INDEX_PATH` | — (required) | Path to the index file |
| `CORPUS_DIR` | — | Directory with the source texts (for snippets and document view) |
| `EMBEDDINGS_PATH` | — | Enables semantic and hybrid modes |
| `EMBEDDING_CACHE` | — | Model cache directory |
| `LOG_LEVEL` | `INFO` | Logging level |

## Project structure

```
src/findex/
├── crawler/        async crawler: fetch, robots.txt, URL canonicalization, crawl loop
├── web/            FastAPI app, schemas, settings, dependencies, templates
├── index.py        serial and parallel index building
├── query.py        query language parser
├── ranking.py      BM25 / TF-IDF scorers
├── vectorized.py   NumPy scorer
├── snippets.py     snippet extraction
├── semantic.py     embeddings, semantic and hybrid search
└── cli.py          Typer CLI
tests/              unit, property-based, API and CLI tests; tests/perf: benchmarks
benchmarks/         reproducible benchmark scripts (indexing, crawler, scorer, search quality)
scripts/            profiling helpers
docs/               architecture, performance, concurrency and search-quality reports
eval/               labelled queries for precision@k
```

More: [architecture and design decisions](docs/architecture.md).

## Development

```bash
uv sync
uv run pytest -m "not slow" --cov
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

CI runs lint, format check, strict type check, tests with coverage and benchmarks on every push.

## Limitations and roadmap

- The index is loaded fully into memory in every worker, so it fits corpora of tens of MB, not millions of
  documents. Next step: a memory-mapped or database-backed posting store.
- The index is read-only: adding documents requires a rebuild. Planned: a document upload API with
  incremental indexing and PostgreSQL for document metadata.
- Pickle is the default index format and is only safe for self-built files.
- No stemming or stop-word handling in the keyword mode.

## License

[MIT](LICENSE)
