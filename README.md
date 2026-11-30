# findex

[![CI](https://github.com/eva-maker/findex/actions/workflows/ci.yml/badge.svg)](https://github.com/eva-maker/findex/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![coverage 96%](https://img.shields.io/badge/coverage-96%25-brightgreen)
![types: pyright strict](https://img.shields.io/badge/types-pyright%20strict-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A search engine built from scratch in Python:** an async web crawler, a parallel inverted-index builder,
BM25 ranking with a boolean query language, semantic and hybrid search, and a FastAPI service with a web UI,
a PostgreSQL-backed document API and search analytics, deployed in Docker.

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
- **PostgreSQL persistence:** async SQLAlchemy 2.0 + asyncpg, Alembic migrations, a documents CRUD API with
  pagination and deduplication, and search analytics (every search is logged in a background task; the
  top-queries report is a single `GROUP BY`).
- **Live indexing:** with `INDEX_SOURCE=database` the search index is built from PostgreSQL and updated
  incrementally: a document is searchable right after `POST` and gone right after `DELETE`, and every
  uvicorn worker catches up through a change log, without restarts.
- **Async crawler** on asyncio + httpx: respects `robots.txt`, per-host rate limits, retries with exponential
  backoff and `Retry-After`, streams pages to JSONL.
- **Parallel indexing** with process / thread executors, benchmarked with and without the GIL.
- **CLI** (`findex index | search | embed | stats | crawl | serve`) built with Typer and Rich.

## Engineering highlights

| | |
|---|---|
| **Profiling-driven optimization** | cProfile showed 96% of time in snippet building; caching token arrays in NumPy made the search page **1286 ms → 2.8 ms** and throughput **7 → 286 RPS** (p95 12.6 s → 235 ms). [Details](docs/performance.md) |
| **Concurrency, measured** | Processes give 1.8× on 4 cores, threads 0.87× under the GIL and 2.6× on free-threaded 3.13t; the async crawler goes from 11 to 79 pages/s at concurrency 20. [Details](docs/concurrency.md) |
| **Live index over PostgreSQL** | Immutable index snapshots swapped atomically, copy-on-write incremental updates, and a transactional change log that every worker replays idempotently. Verified with property-based tests (incremental == rebuilt from scratch) and 30 concurrent writes against 2 workers. [Details](docs/architecture.md#live-indexing) |
| **Search quality, evaluated** | precision@5 on labelled queries: semantic search wins on paraphrased queries (0.28 vs 0.16), BM25 is as good on keyword queries. [Details](docs/search-quality.md) |
| **Quality gates** | 450+ tests (unit, property-based with Hypothesis, API, CLI, crawler with `httpx.MockTransport`, database tests against PostgreSQL in CI, a test that migrations match the models), 96% coverage, `pyright --strict`, ruff, Docker Compose smoke test in CI. |

## Tech stack

Python 3.14 · FastAPI · Pydantic / pydantic-settings · Uvicorn · Jinja2 · PostgreSQL · SQLAlchemy 2.0 (async) ·
asyncpg · Alembic · asyncio · httpx · NumPy ·
fastembed (ONNX) · Typer · Rich · pytest · Hypothesis · pytest-benchmark · pyright · ruff · uv · Docker ·
Docker Compose · GitHub Actions · Render

## Quickstart

### Docker Compose (full stack)

```bash
docker compose up --build
```

This starts PostgreSQL, applies migrations, imports the sample corpus into the database and runs the service
with two workers and the index built from the database. Open http://localhost:8000 (UI) or
http://localhost:8000/docs (interactive API docs), then try it:

```bash
curl -X POST http://localhost:8000/api/v1/documents -H "Content-Type: application/json" \
  -d '{"title": "Zeppelins", "content": "Airships over the harbour at dawn."}'
curl "http://localhost:8000/search?q=airships"      # found immediately
```

### Docker (search only, no database)

```bash
docker build -t findex .
docker run --rm -p 8000:8000 findex
```

The image builds the index from `sample_corpus/` (11 short public-domain texts) during the build. Without
`DATABASE_URL` the service runs read-only; this is how the live demo is deployed.

### Local (with [uv](https://docs.astral.sh/uv/))

```bash
uv sync
uv run findex index sample_corpus --out index.bin
uv run findex search index.bin '"chess" OR computer' -k 5
INDEX_PATH=index.bin CORPUS_DIR=sample_corpus uv run findex serve --port 8000
```

With a local PostgreSQL:

```bash
cp .env.example .env            # edit DATABASE_URL if needed
uv run alembic upgrade head
uv run findex db import sample_corpus
INDEX_SOURCE=database uv run findex serve   # or keep the file index: uv run findex serve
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
| `GET /health` | `{"status": "ok", "database": "ok"}`; 503 while the index is not loaded |
| `GET /`, `GET /doc/{doc_id}` | Web UI |
| `POST /api/v1/documents` | Store a document (`{"title", "content"}`) → 201; same content again → 409 |
| `GET /api/v1/documents?limit=&offset=` | Paginated list of stored documents |
| `GET /api/v1/documents/{id}` | Document with content; unknown id → 404 |
| `DELETE /api/v1/documents/{id}` | Delete → 204; unknown id → 404 |
| `GET /api/v1/analytics/top-queries?limit=&days=` | Most frequent searches with average latency and zero-result rate |

The `/api/v1` endpoints need a database and answer 503 without one. With `INDEX_SOURCE=file` (the default)
search uses the prebuilt index file and never depends on the database; with `INDEX_SOURCE=database` the
documents table is the source of truth and search follows it.

```bash
curl "https://findex-4f0r.onrender.com/search?q=chess&k=3"

curl -X POST http://localhost:8000/api/v1/documents \
  -H "Content-Type: application/json" \
  -d '{"title": "Note", "content": "Chess engines and electronic brains."}'
curl "http://localhost:8000/api/v1/analytics/top-queries?days=7"
```

Configuration is read from environment variables (or `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `INDEX_SOURCE` | `file` | `file`: prebuilt index file, read-only; `database`: index built from the documents table and kept in sync |
| `INDEX_PATH` | — | Path to the index file (required with `INDEX_SOURCE=file`) |
| `CORPUS_DIR` | — | Directory with the source texts (for snippets and document view) |
| `DATABASE_URL` | — | PostgreSQL URL (`postgresql://user:pass@host/db`); enables `/api/v1` and search logging |
| `INDEX_SYNC_INTERVAL` | `2.0` | Seconds between checks for changes made by other workers |
| `EMBEDDINGS_PATH` | — | Enables semantic and hybrid modes (file index only) |
| `EMBEDDING_CACHE` | — | Model cache directory |
| `LOG_LEVEL` | `INFO` | Logging level |

## Project structure

```
src/findex/
├── crawler/        async crawler: fetch, robots.txt, URL canonicalization, crawl loop
├── db/             SQLAlchemy models, async session, repositories
├── web/            FastAPI app, routers (/api/v1), schemas, settings, dependencies, templates
├── index.py        serial and parallel index building
├── live.py         incremental copy-on-write index updates, search snapshots
├── store.py        document stores: files on disk or documents loaded from the database
├── query.py        query language parser
├── ranking.py      BM25 / TF-IDF scorers
├── vectorized.py   NumPy scorer
├── snippets.py     snippet extraction
├── semantic.py     embeddings, semantic and hybrid search
└── cli.py          Typer CLI
migrations/         Alembic migrations
tests/              unit, property-based, API, CLI and database tests; tests/perf: benchmarks
benchmarks/         reproducible benchmark scripts (indexing, crawler, scorer, search quality)
scripts/            profiling helpers
docs/               architecture, performance, concurrency and search-quality reports
eval/               labelled queries for precision@k
```

More: [architecture and design decisions](docs/architecture.md).

## Development

```bash
uv sync
uv run pytest -m "not slow" --cov                     # database tests use SQLite by default
TEST_DATABASE_URL=postgresql://findex:findex@localhost:5432/findex_test uv run pytest tests/test_db_*.py
uv run alembic revision --autogenerate -m "describe change"   # after changing db/models.py
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

CI runs lint, format check, strict type check, tests with coverage against a PostgreSQL service container,
benchmarks, and a Docker Compose smoke test of the whole stack on every push.

## Limitations and roadmap

- The index is loaded fully into memory in every worker, so it fits corpora of tens of MB, not millions of
  documents. Next step: a memory-mapped or database-backed posting store.
- Every worker keeps the whole index and all texts in memory, and an update rebuilds the NumPy scorer
  arrays (O(total postings)). Fine for thousands of documents; beyond that the next step would be a
  segmented index (small new segments merged in the background) or a dedicated search engine.
- Semantic search works only with the file index: vectors are computed offline for a fixed corpus.
- Pickle is the default index format and is only safe for self-built files.
- No stemming or stop-word handling in the keyword mode.

## License

[MIT](LICENSE)
