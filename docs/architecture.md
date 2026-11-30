# Architecture

findex is a single Python package (`src/findex`) with three entry points that share one core:
the `findex` CLI, the FastAPI service and the async crawler.

```mermaid
flowchart LR
    subgraph Ingestion
        C[Async crawler<br/>findex crawl] -->|JSONL, streamed| J[(pages.jsonl)]
        T[(.txt corpus)]
    end
    subgraph Indexing
        J --> I[Index builder<br/>serial / threads / processes]
        T --> I
        I -->|pickle / JSON| B[(index.bin)]
        T --> E[Embedder<br/>findex embed]
        E --> V[(embeddings.npz)]
    end
    subgraph Serving
        B --> S[Search core<br/>query parser + BM25/TF-IDF<br/>NumPy scorer + snippets]
        V --> S
        S --> CLI[CLI<br/>findex search]
        S --> API[FastAPI<br/>REST + HTML UI]
    end
    API <-->|documents CRUD,<br/>search log, analytics| PG[(PostgreSQL)]
    T -->|findex db import| PG
    PG -->|INDEX_SOURCE=database:<br/>initial load + change log| S
```

## Modules

| Module | Responsibility |
|---|---|
| `crawler/` | `fetch` (timeouts, retries with exponential backoff + jitter, `Retry-After`), `robots` (per-host cached `robots.txt`), `crawl` (queue, `TaskGroup` workers, global and per-host semaphores, politeness delay), `urls` (canonicalization) |
| `corpus.py`, `tokens.py` | Streaming document readers (`.txt` and crawler JSONL), Unicode-normalized tokenizer |
| `index.py` | Inverted index build: `build_partial` per chunk of files + `merge`; serial, thread and process executors |
| `models.py` | `Index` (a `collections.abc.Mapping` of term → postings), `Posting`, `DocMeta` |
| `serialize.py` | Index persistence: pickle (default, fast) or JSON (safe to load); any broken file is reported as `IndexLoadError` |
| `query.py` | Query language: lexer + recursive-descent parser into an AST (`Term`, `Phrase`, `And`, `Or`, `Not`) |
| `search.py` | Boolean operations on sorted posting lists (merge-based and set-based) |
| `ranking.py`, `vectorized.py` | BM25 / TF-IDF scorers behind a `Protocol`; NumPy CSR scorer with `argpartition` top-k |
| `snippets.py` | Snippet window selection (O(n) sliding window) over cached NumPy token arrays |
| `semantic.py` | Chunking, `fastembed` (ONNX MiniLM) embeddings, cosine search, Reciprocal Rank Fusion |
| `db/` | SQLAlchemy 2.0 models (`Document`, `DocumentEvent`, `SearchQuery`), async engine and session factory, repositories with all SQL, `IndexSynchronizer` |
| `live.py` | `SearchSnapshot` (index + document store) and incremental copy-on-write updates |
| `store.py` | `DocumentStore` protocol: `FileStore` (`.txt` files) and `MemoryStore` (documents from the database) |
| `web/` | FastAPI app factory, `/api/v1` routers, settings (`pydantic-settings`), dependencies, Pydantic schemas, Jinja2 templates |
| `migrations/` | Alembic migrations, run through the same async engine as the app |
| `cli.py` | Typer CLI: `index`, `search`, `embed`, `stats`, `crawl`, `serve` |

## Key design decisions

**Own inverted index instead of Elasticsearch/SQLite FTS.** The goal of the project is to understand and
measure how full-text search works: posting lists, ranking formulas, query parsing. The core has no
search-engine dependency.

**Parallel indexing by contiguous `doc_id` ranges.** Each chunk gets a pre-assigned `doc_id` range, so
`merge` only concatenates posting lists and they stay sorted. Workers receive file paths, not text, to keep
inter-process traffic small. On CPython with the GIL, processes give 1.8× on 4 workers; threads only help on
the free-threaded build (see [concurrency.md](concurrency.md)).

**The crawler never indexes.** Tokenization is pure CPU without `await`; running it inside a coroutine
would stall the event loop. The crawler only streams raw pages to JSONL; indexing is a separate step.

**Pydantic only at the edges.** Request/response validation uses Pydantic models (`web/schemas.py`);
internals use frozen `dataclass(slots=True)` types, which are cheaper and keep the core framework-free.

**Index loaded once per worker.** The index and snippet token arrays are built in the FastAPI `lifespan`
handler and injected with `Depends`. This trades ~40 MiB of RAM per worker for a ~450× faster search page
(see [performance.md](performance.md)).

**Hybrid search by rank, not by score.** BM25 scores and cosine similarities live on different scales,
so the hybrid mode merges result lists by Reciprocal Rank Fusion: `score = Σ 1 / (60 + rank)`.

**Semantic mode is opt-in.** It is enabled only when `EMBEDDINGS_PATH` is set, so the service fits into a
512 MB free-tier instance without the model loaded.

**PostgreSQL is optional.** Without `DATABASE_URL` the service is read-only and `/api/v1` answers 503; the
public demo runs this way on a free instance. The engine connects lazily, so the service starts while the
database is down, and `/health` reports `database: unavailable` instead of failing.

**Async SQLAlchemy, sync search.** Database endpoints are `async def` with `asyncpg`. Search endpoints stay
plain `def`: the work is CPU-bound, so FastAPI runs them in its thread pool instead of blocking the event loop.

**Search logging never slows down or breaks search.** Each search is written in a FastAPI background task
after the response is sent; database errors there are logged and swallowed. Only the first page of a search
is logged, so pagination does not inflate the statistics.

**Repository layer.** All SQL lives in `db/repository.py`; routers deal with Python objects and HTTP only.
Handlers commit explicitly, so `201 Created` is returned only after the row is stored.

**Deduplication in the database.** Documents carry a SHA-256 of their content under a unique constraint.
The repository checks first for a friendly 409, and still handles `IntegrityError` for concurrent inserts.

**Portable models, tested migrations.** Column types are portable, so the same tests run on SQLite locally
(fast, no setup) and on PostgreSQL in CI. A test applies all migrations, compares the resulting schema with the
models (`alembic.autogenerate.compare_metadata`), and rolls them back.

## Live indexing

With `INDEX_SOURCE=database` the documents table is the source of truth and each worker's in-memory index
follows it.

```mermaid
sequenceDiagram
    participant C as Client
    participant W1 as Worker 1
    participant DB as PostgreSQL
    participant W2 as Worker 2
    C->>W1: POST /api/v1/documents
    W1->>DB: BEGIN; advisory lock; INSERT document; INSERT event; COMMIT
    W1->>DB: events after my last id
    W1->>W1: build new snapshot (off the event loop), swap reference
    W1-->>C: 201 Created (already searchable here)
    loop every INDEX_SYNC_INTERVAL
        W2->>DB: events after my last id
        W2->>W2: apply, swap reference
    end
```

**Immutable snapshots.** Search reads one `SearchSnapshot` (index + document store) per request; FastAPI caches
the dependency, so the index and the texts used for snippets always match. An update never mutates a snapshot:
it builds a new one in a worker thread and publishes it with a single assignment. A search that is already
running keeps the old snapshot, so there are no locks on the read path and no half-updated state.

**Copy-on-write, incremental.** Only changed documents are tokenized; only the posting lists of their terms are
copied (merged in `doc_id` order), every other list is shared with the previous snapshot. Property-based tests
check that any sequence of additions and removals gives exactly the index built from scratch, and that the old
snapshot is unchanged.

**Change log (`document_events`).** Every create/delete writes an event in the same transaction as the change,
so the log can never disagree with the table. Each worker remembers the last event id it applied and catches up:
the writing worker right after its commit (read-your-writes), the others within `INDEX_SYNC_INTERVAL`.

**Idempotent apply.** For a batch of events the worker takes the touched ids, removes them from its index and
re-adds whichever still exist, using their *current* rows. Reading an event twice is therefore harmless, which
also makes startup simple: read the last event id first, then all documents; changes committed in between are
both loaded and replayed.

**Commit order = id order.** Event ids come from a sequence at insert time, but transactions can commit in a
different order; a worker that already read event 11 would then skip event 10 forever. Document writes take a
transaction-level advisory lock (`pg_advisory_xact_lock`), so they commit one at a time and ids become visible
in order. Writes are rare compared with searches, so serializing them is cheap.

**Failure handling.** The data is committed before indexing, so an indexing error never fails a write: the
request returns 201/204 and the background loop retries. At startup in database mode the service fails fast if
it cannot load the documents.

## Error handling

- Bad query syntax → `QueryError` → HTTP 400 with a readable message; invalid parameters → 422 (FastAPI).
- Unknown document → 404; index not loaded → `/health` returns 503; database not configured → 503 on
  `/api/v1`; duplicate document → 409.
- Any unexpected exception is logged with a request id and returned as a clean 500 with the same id in
  the `X-Request-ID` header.
- The crawler treats a 5xx/timeout on `robots.txt` as "disallow all", a 4xx as "allow all"; redirect loops
  are recorded as errors without retries.
