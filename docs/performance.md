# Performance: profiling and optimization

All numbers below were measured on one laptop (Intel Core i7-6700HQ, 4 cores / 8 threads, Windows 10,
Python 3.14) on a 20-book Project Gutenberg corpus (~15 MB, 1 374 875 tokens, 57 901 unique terms),
unless stated otherwise. Medians of several runs.

## 1. Find the bottleneck first

cProfile over 10 searches for `war OR money OR gold` (the profiler inflates code with millions of tiny
calls, so only the order of functions is trusted, not the seconds):

| # | Function | Own time | Calls |
|---|---|---:|---:|
| 1 | `tokens.token_spans` | 27.1 s | 10 422 346 |
| 2 | `snippets._best_center` | 5.7 s | 100 |
| 3 | `snippets._find_matches` | 3.2 s | 100 |

`make_snippet` took 96% of the time; the BM25 scorer was not even in the top 15. Every request re-tokenized
ten whole books just to build snippets.

Flame graphs: [before](search.svg) and [after](search_after.svg). They are built from cProfile with
`flameprof`, because `py-spy` does not support Python 3.14 yet.

## 2. What was changed

| Change | Result |
|---|---|
| Book tokens are computed once and stored as NumPy `int32` arrays (term id, start, end); matches found with `np.isin` | search page with snippets: **1286 ms → 2.8 ms** (median) |
| `_best_center`: sliding window with a counter instead of O(m²) | 5.7 s per 100 calls → 1.3 s per 2000 calls; snippets are byte-for-byte identical (test) |
| BM25 / TF-IDF scorer on NumPy (CSR postings, `argpartition` top-k) | on 20 docs **0.2–0.8×** of the pure-Python loop (overhead dominates); on **50 000 synthetic docs 16–22× faster**; identical ranking up to ties (test) |
| Position-free `tokenize` for indexing | only 1.11× (1.93 s → 1.74 s) |

The vectorized scorer is kept because it is what scales, but on the real 20-document corpus it does not
matter: the lesson is to optimize what the profiler shows, not what looks slow.

**Cost of the speedup:** token arrays and texts stay in memory (~40 MiB steady, ~120 MiB peak during build,
per uvicorn worker), and the arrays are built at server start in `lifespan` (otherwise the first request to a
book would cost ~2.1 s). The next bottleneck is `np.isin` in the snippet (~2 ms per snippet).

## 3. Load testing

[`oha`](https://github.com/hatoo/oha), 30 s, `GET /search?q=chess`, 1 uvicorn worker:

| Target | Concurrency | RPS | p50, ms | p95, ms | p99, ms |
|---|---:|---:|---:|---:|---:|
| local, before | 50 | 7.2 | 7921 | 12600 | 15181 |
| **local, after** | 50 | **286.2** | **168** | **235** | **292** |
| Render free tier, before | 20 | 6.3 | 3392 | 4495 | 4600 |
| **Render free tier, after** | 20 | **54.7** | **392** | **498** | **638** |

About 150 ms of the Render latency is network (`DNS+dialup` in `oha`). Raw outputs: [`docs/oha/`](oha/).

## 4. Memory: how postings are stored

`tracemalloc`, building postings for the whole corpus:

| Posting representation | Peak memory | vs plain | Bytes per posting |
|---|---:|---:|---:|
| plain `@dataclass` | 24.86 MB | — | 96.0 |
| `@dataclass(slots=True)` | 21.40 MB | −14% | 56.0 |
| `array('I')` | 18.98 MB | −24% | 8.5 |

The total saving is smaller than the per-posting one because postings are only part of the index.
`Posting` stays a frozen slots dataclass for readability; the NumPy scorer uses CSR arrays instead.

Generators vs lists for reading and tokenizing the corpus: same time (8.0 s vs 7.1 s), but **4.5× less
peak memory** (19 MB vs 86 MB), because 1.37 M token strings never live in memory at once.

## 5. Cost of positional index

| Index | Build time | Peak memory | File size |
|---|---:|---:|---:|
| without positions | 9.7 s | 34 MB | 2.6 MB |
| with positions | 12.5 s | 105 MB | 8.3 MB |

Positions cost +28% time and ~3× memory and disk, and are needed only for phrase queries (`"old man"`),
so they are opt-in (`findex index --positions`).

## Reproduce

```bash
uv run python -m cProfile -o search.prof scripts/profile_search.py index.bin data/raw "war OR money OR gold" 200
uv run python -m benchmarks.numpy_scorer index.bin --corpus data/raw --synthetic-docs 50000
uv run python benchmarks/tokenize_memory.py data/raw
oha -z 30s -c 50 "http://127.0.0.1:8000/search?q=chess"
```

Micro-benchmarks also run in CI with `pytest-benchmark` (`tests/perf/`), and results are uploaded as a
build artifact.
