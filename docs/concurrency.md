# Concurrency: processes, threads, GIL and asyncio

Same machine and corpus as in [performance.md](performance.md).

## Parallel indexing (CPU-bound)

`build_index` is split into `build_partial(paths, first_doc_id)` and `merge(parts)`. `plan_chunks` splits the
sorted file list into contiguous chunks of roughly equal size in bytes (from `stat`, without reading files),
and each chunk gets its own `doc_id` range, so merge only concatenates posting lists. Correctness is checked
by tests for all three executors, including a Hypothesis property: *however the corpus is split into
contiguous chunks, `merge` produces the same index as one chunk*. A crashing worker fails the build with
the worker's traceback instead of hanging (tested with `os._exit` and a broken UTF-8 file).

### CPython 3.14 (GIL enabled)

| Executor | Workers | Wall, s | CPU, s | Parent RSS, MB | Speedup |
|---|---:|---:|---:|---:|---:|
| serial | 1 | 2.94 | 2.94 | 44 | 1.00× |
| threads | 4 | 3.37 | 3.38 | 49 | 0.87× |
| threads | 8 | 3.36 | 3.39 | 56 | 0.87× |
| processes | 1 | 4.01 | 3.56 | 78 | 0.73× |
| processes | 2 | 2.37 | 3.70 | 68 | 1.24× |
| **processes** | **4** | **1.63** | 4.72 | 60 | **1.81×** |
| processes | 8 | 1.72 | 7.45 | 61 | 1.71× |

### CPython 3.13t (free-threaded, GIL disabled)

| Executor | Workers | Wall, s | CPU, s | Parent RSS, MB | Speedup |
|---|---:|---:|---:|---:|---:|
| serial | 1 | 3.45 | 3.45 | 52 | 1.00× |
| threads | 2 | 1.92 | 3.42 | 58 | 1.80× |
| threads | 4 | 1.32 | 3.98 | 81 | 2.61× |
| threads | 8 | 1.24 | 4.91 | 86 | 2.79× |

![Speedup vs workers](speedup.png)

**Takeaways**

- With the GIL, threads give nothing for CPU-bound work: CPU time equals wall time, i.e. one core is busy.
- Processes give 1.81× on 4 workers, but cost 2.5× more total CPU on 8 workers (interpreter start-up and
  ~3 MB of pickled partial indexes sent back to the parent).
- Merge is cheap (0.02–0.04 s, ~1%), yet the Karp–Flatt serial fraction is ~0.41 on 4 workers. The likely
  reason is load imbalance: the largest book is 23.8% of all tokens, and a book is never split, which caps
  speedup at ~4.2×.
- Without the GIL, threads beat processes (2.61× on 4) with less CPU, but all partial indexes live in one
  process, so memory grows.
- Default executor is `processes` with `min(4, cpu_count)` workers, as measured best on this machine.

### Data races the GIL does not prevent

4 threads counting 423 062 tokens (worst of 5 runs):

| Variant | 3.14 (GIL) lost updates | 3.13t (no GIL) lost updates | Time on 3.13t, s |
|---|---:|---:|---:|
| shared `int` with `+= 1` | 0 | 312 177 (73.8%) | 0.185 |
| shared `Counter` | 14 | 7 719 (1.8%) | 0.410 |
| shared `Counter` under `Lock` | 0 | 0 | 1.210 |
| per-thread `Counter`, merged at the end | 0 | 0 | **0.116** |

The GIL hides races rather than removing them. The fastest correct fix is not a lock but not sharing state,
which is exactly the `build_partial` + `merge` design.

## Async crawler (I/O-bound)

`findex crawl` runs in one thread on an asyncio event loop: a queue of URLs, workers in a `TaskGroup`,
a global semaphore plus one per host, a minimum delay between requests to the same host, per-host cached
`robots.txt`, retries only for 429 / 5xx / timeouts with exponential backoff, jitter and `Retry-After`.
Pages are streamed to JSONL and flushed one by one, so memory does not grow with the crawl.

Benchmark against a local mirror site (`benchmarks/mirror_server.py`, 400 pages, **artificial 50 ms latency**,
injected 429/503 errors, a redirect loop and a `robots.txt`-disallowed section), `max_pages = 200`:

| Concurrency | Per host | Delay, s | Wall, s | Pages/s | Peak RSS, MB | Crawler CPU, s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 17.78 | 11.3 | 56 | 4.33 |
| 5 | 5 | 0 | 4.67 | 42.8 | 56 | 2.55 |
| **20** | **20** | **0** | **2.53** | **79.0** | 58 | 2.28 |
| 20 | 2 | 0 | 9.69 | 20.6 | 56 | 3.44 |
| 20 | 2 | 0.1 | 21.15 | 9.5 | 56 | 4.52 |

- 5 concurrent requests give 3.8×, because waiting for the network overlaps; at 20 the single event-loop
  thread is ~90% busy, so the crawler itself becomes CPU-bound.
- Polite mode (2 per host, 0.1 s delay) is deliberately ~8× slower: 9.5 pages/s against a 10 req/s ceiling.
- Keep-alive connections changed almost nothing, so connection setup was not the bottleneck.

**A blocking call found with asyncio debug mode.** `--debug` reported
`Executing <Task ... run_crawl()> took 0.603 seconds`: creating the `httpx` client loads TLS certificates
synchronously. It was moved to `asyncio.to_thread`, and the warning disappeared.

Example of fault handling from `crawl.log` (messages translated, timestamps omitted):

```
INFO retry http://127.0.0.1:8765/p/17: attempt 1/4 failed (http_429), waiting 1.18 s, Retry-After=1
INFO http://127.0.0.1:8765/p/17 status=200 bytes=3483 ms=1594 attempts=2
INFO http://127.0.0.1:8765/private/secret SKIP robots.txt
INFO http://127.0.0.1:8765/loop/a status=- bytes=0 ms=988 attempts=1 error=redirect_loop
```

## Reproduce

```bash
uv run python -m benchmarks.parallel_index data/raw --tag gil
uv run --group bench python -m benchmarks.plot_speedup docs/benchmarks/bench_gil.json -o docs/speedup.png
uv run python -m benchmarks.mirror_server --port 8765 --faults
uv run findex crawl http://127.0.0.1:8765/ --max-pages 200 --concurrency 20 --per-host 20 --delay 0
uv run python -m benchmarks.crawl
```

Raw results: [`docs/benchmarks/`](benchmarks/).
