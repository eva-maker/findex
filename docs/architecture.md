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
| `web/` | FastAPI app factory, settings (`pydantic-settings`), dependencies, Pydantic schemas, Jinja2 templates |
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

## Error handling

- Bad query syntax → `QueryError` → HTTP 400 with a readable message; invalid parameters → 422 (FastAPI).
- Unknown document → 404; index not loaded → `/health` returns 503.
- Any unexpected exception is logged with a request id and returned as a clean 500 with the same id in
  the `X-Request-ID` header.
- The crawler treats a 5xx/timeout on `robots.txt` as "disallow all", a 4xx as "allow all"; redirect loops
  are recorded as errors without retries.
