"""Benchmark: how much parallel indexing helps.

Run from the repository root:

    uv run python -m benchmarks.parallel_index data/raw --tag gil

The script runs an "executor x number of workers" grid, each cell
``--repeat`` times (3 by default), and prints a table of MEDIANS as
Markdown, ready for the docs. Results also go to JSON (``--out``), which
``benchmarks/plot_speedup.py`` turns into a chart.

Every measurement runs in a fresh Python process (``--child``), so the memory peak
of one cell does not leak into the next, and imports and caches of a previous run
do not help the next one. The OS file cache is smoothed out by the median, and the
corpus is read once before the grid to warm it up.

Columns:
  wall      wall-clock time from planning chunks to the finished index;
  CPU       total CPU time of all threads and all worker processes;
  RSS       peak memory of the PARENT process (worker processes not included);
  merge     time of the serial merge of partial indexes;
  speedup   serial wall time / wall time of this run;
  f         the Karp–Flatt "serial fraction": the share of work that would have
              to be serial for Amdahl's law to give THIS speedup.
              f = (1/S - 1/N) / (1 - 1/N), where S is the speedup and N the workers.
              The speedup ceiling is 1/f. Not computed for S < 1 (slower than the loop).
"""

import argparse
import json
import os
import pickle
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TypedDict

from findex.corpus import list_document_paths
from findex.index import (
    EXECUTOR_NAMES,
    ExecutorName,
    build_partials,
    merge,
    plan_chunks,
    worker_cpu_seconds,
)

MB = 1024 * 1024


class Run(TypedDict):
    """One run (one cell, one repetition)."""

    executor: str
    workers: int
    chunks: int
    wall: float
    build_wall: float
    merge_wall: float
    cpu: float
    worker_cpu: float
    rss_mb: float | None
    pickle_bytes: int
    pickle_s: float
    docs: int
    terms: int
    tokens: int
    the_freq: int
    gil: bool | None


class Row(TypedDict):
    """A table cell: medians over repetitions."""

    executor: str
    workers: int
    chunks: int
    wall: float
    cpu: float
    rss_mb: float | None
    merge_wall: float
    pickle_bytes: int
    pickle_s: float
    speedup: float
    serial_fraction: float | None
    runs: int


class Meta(TypedDict):
    tag: str
    date: str
    cpu_model: str
    logical_cores: int
    python: str
    gil: bool | None
    positions: bool
    repeat: int
    docs: int
    serial_wall: float
    merge_share: float


# --- memory -----------------------------------------------------------------------------

if sys.platform == "win32":

    def peak_rss_mb() -> float | None:
        """Peak working set of this process in MB; None on failure."""
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS from psapi.h
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(Counters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            ok = psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            if not ok:
                return None
            return counters.PeakWorkingSetSize / MB
        except (OSError, AttributeError) as error:
            sys.stderr.write(f"could not get RSS on Windows: {error}\n")
            return None

else:

    def peak_rss_mb() -> float | None:
        """Peak resident set size of this process in MB (ru_maxrss: KB on Linux, bytes on macOS)."""
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / MB if sys.platform == "darwin" else peak / 1024


def gil_enabled() -> bool | None:
    """sys._is_gil_enabled() (Python 3.13+); None if the interpreter does not have it."""
    check = getattr(sys, "_is_gil_enabled", None)
    return bool(check()) if callable(check) else None


def cpu_model() -> str:
    """CPU model for the report (as far as it can be found without extra packages)."""
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            with key:
                value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
            return " ".join(str(value).split())
        if sys.platform == "darwin":
            done = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            )
            return done.stdout.strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError) as error:
        sys.stderr.write(f"could not determine the CPU model: {error}\n")
    return platform.processor() or "unknown CPU"


# --- one measurement (child process) -------------------------------------------------------------


def measure(
    corpus: Path, executor: ExecutorName, workers: int, chunks: int | None, positions: bool
) -> Run:
    paths = list_document_paths(corpus)
    wanted = chunks if chunks is not None else (1 if executor == "serial" else workers)

    cpu_start = time.process_time()
    t0 = time.perf_counter()
    plan = plan_chunks(paths, wanted)
    parts = build_partials(plan, positions=positions, workers=workers, executor=executor)
    t1 = time.perf_counter()
    cpu_built = time.process_time() - cpu_start

    # Cost of inter-process data transfer: how many bytes go from workers to the parent and how
    # long dumps+loads of that data take. Measured OUTSIDE the wall/CPU measurement, and only
    # for processes (threads and the loop transfer nothing).
    pickle_bytes = 0
    pickle_s = 0.0
    if executor == "processes":
        p0 = time.perf_counter()
        for part in parts:
            blob = pickle.dumps(part, protocol=pickle.HIGHEST_PROTOCOL)
            pickle_bytes += len(blob)
            pickle.loads(blob)
        pickle_s = time.perf_counter() - p0

    worker_cpu = worker_cpu_seconds(parts)
    cpu_merge_start = time.process_time()
    t2 = time.perf_counter()
    index = merge(parts)
    t3 = time.perf_counter()
    cpu_merged = time.process_time() - cpu_merge_start

    return Run(
        executor=executor,
        workers=workers,
        chunks=len(plan),
        wall=(t1 - t0) + (t3 - t2),
        build_wall=t1 - t0,
        merge_wall=t3 - t2,
        cpu=cpu_built + cpu_merged + worker_cpu,
        worker_cpu=worker_cpu,
        rss_mb=peak_rss_mb(),
        pickle_bytes=pickle_bytes,
        pickle_s=pickle_s,
        docs=index.num_docs,
        terms=len(index),
        tokens=sum(m.length for m in index.docs()),
        the_freq=sum(p.freq for p in index.get("the", [])),
        gil=gil_enabled(),
    )


# --- grid (parent process) --------------------------------------------------------------


def run_child(
    corpus: Path, executor: str, workers: int, chunks: int | None, positions: bool
) -> Run:
    command = [
        sys.executable,
        "-m",
        "benchmarks.parallel_index",
        "--child",
        str(corpus),
        "--executor",
        executor,
        "--workers",
        str(workers),
    ]
    if chunks is not None:
        command += ["--chunks", str(chunks)]
    if positions:
        command.append("--positions")
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    sys.stderr.write(done.stderr)  # usually empty; shows why, say, RSS is n/a
    if done.returncode != 0:
        raise SystemExit(f"measurement {executor} x {workers} failed (exit code {done.returncode})")
    run: Run = json.loads(done.stdout.strip().splitlines()[-1])
    return run


def median_or_none(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def build_grid(workers: Sequence[int], executors: Sequence[str]) -> list[tuple[str, int]]:
    grid: list[tuple[str, int]] = []
    if "serial" in executors:
        grid.append(("serial", 1))
    for executor in executors:
        if executor != "serial":
            grid += [(executor, w) for w in workers]
    return grid


def summarize(
    cells: dict[tuple[str, int], list[Run]],
) -> tuple[list[Row], float, float]:
    """Medians over repetitions, speedup, and the Amdahl ceiling."""
    serial_runs = cells.get(("serial", 1))
    base_runs = serial_runs or cells[min(cells, key=lambda key: key[1])]
    serial_wall = statistics.median(r["wall"] for r in base_runs)

    # The serial part that can be measured directly is merge. Take it from the process run
    # with the most workers (most chunks, so the most expensive merge).
    process_cells = [key for key in cells if key[0] == "processes"]
    merge_source = max(process_cells, key=lambda key: key[1]) if process_cells else None
    merge_wall = (
        statistics.median(r["merge_wall"] for r in cells[merge_source]) if merge_source else 0.0
    )
    merge_share = merge_wall / serial_wall if serial_wall else 0.0

    rows: list[Row] = []
    for (executor, workers), runs in cells.items():
        wall = statistics.median(r["wall"] for r in runs)
        speedup = serial_wall / wall if wall else 0.0
        fraction = None
        if executor != "serial" and workers >= 2 and speedup > 0:
            candidate = (1 / speedup - 1 / workers) / (1 - 1 / workers)
            fraction = candidate if 0 <= candidate <= 1 else None
        rows.append(
            Row(
                executor=executor,
                workers=workers,
                chunks=runs[0]["chunks"],
                wall=wall,
                cpu=statistics.median(r["cpu"] for r in runs),
                rss_mb=median_or_none([r["rss_mb"] for r in runs]),
                merge_wall=statistics.median(r["merge_wall"] for r in runs),
                pickle_bytes=int(statistics.median(r["pickle_bytes"] for r in runs)),
                pickle_s=statistics.median(r["pickle_s"] for r in runs),
                speedup=speedup,
                serial_fraction=fraction,
                runs=len(runs),
            )
        )
    return rows, serial_wall, merge_share


def render_markdown(meta: Meta, rows: Sequence[Row]) -> str:
    gil = {True: "GIL enabled", False: "GIL disabled", None: "GIL: unknown"}[meta["gil"]]
    lines = [
        f"Machine: {meta['cpu_model']}, logical cores: {meta['logical_cores']}. "
        f"Python {meta['python']} ({gil}). Corpus: {meta['docs']} books, "
        f"{'with positions' if meta['positions'] else 'without positions'}. "
        f"Every cell is the median of {meta['repeat']} runs.",
        "",
        "| Executor | Workers | Chunks | Wall, s | CPU, s | Parent RSS, MB | Merge, s "
        "| Speedup | f |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        rss = f"{row['rss_mb']:.0f}" if row["rss_mb"] is not None else "n/a"
        fraction = f"{row['serial_fraction']:.2f}" if row["serial_fraction"] is not None else "—"
        lines.append(
            f"| {row['executor']} | {row['workers']} | {row['chunks']} | {row['wall']:.2f} "
            f"| {row['cpu']:.2f} | {rss} | {row['merge_wall']:.2f} "
            f"| {row['speedup']:.2f}× | {fraction} |"
        )
    process_rows = [r for r in rows if r["executor"] == "processes" and r["pickle_bytes"]]
    if process_rows:
        biggest = max(process_rows, key=lambda r: r["workers"])
        lines += [
            "",
            f"Data transfer between processes (processes, {biggest['workers']} workers): workers "
            f"return {biggest['pickle_bytes'] / MB:.1f} MB of pickled data to the parent; "
            f"dumps+loads of that data in one process take ≈ {biggest['pickle_s']:.2f} s.",
        ]
    if meta["merge_share"] > 0:
        lines += [
            "",
            f"Merge in the parent process takes {meta['merge_share'] * 100:.1f}% of the serial "
            f"wall time ({meta['serial_wall']:.2f} s). Column f is the serial fraction implied by "
            "the measured speedup (Karp–Flatt); the speedup ceiling is 1/f.",
        ]
    return "\n".join(lines)


def parent_main(args: argparse.Namespace) -> int:
    corpus: Path = args.corpus
    paths = list_document_paths(corpus)
    if not paths:
        raise SystemExit(f"no .txt files in {corpus}")
    logical = os.cpu_count() or 1
    workers = sorted({int(w) for w in args.workers.split(",")} | {logical})
    executors = [e for e in args.executors.split(",") if e]
    for executor in executors:
        if executor not in EXECUTOR_NAMES:
            raise SystemExit(f"unknown executor: {executor}")
    grid = build_grid(workers, executors)

    print(f"Corpus: {len(paths)} files. Warming up the file cache...", file=sys.stderr)
    for path in paths:
        path.read_bytes()

    cells: dict[tuple[str, int], list[Run]] = {}
    fingerprint: tuple[int, int, int, int] | None = None
    for executor, count in grid:
        for attempt in range(args.repeat):
            print(f"  {executor} x {count}, run {attempt + 1}/{args.repeat}", file=sys.stderr)
            run = run_child(corpus, executor, count, args.chunks, args.positions)
            seen = (run["docs"], run["terms"], run["tokens"], run["the_freq"])
            if fingerprint is None:
                fingerprint = seen
            elif seen != fingerprint:
                raise SystemExit(
                    f"{executor} x {count} produced a DIFFERENT index: {seen} != {fingerprint}"
                )
            cells.setdefault((executor, count), []).append(run)

    rows, serial_wall, merge_share = summarize(cells)
    first = next(iter(cells.values()))[0]
    meta = Meta(
        tag=args.tag,
        date=date.today().isoformat(),
        cpu_model=cpu_model(),
        logical_cores=logical,
        python=platform.python_version(),
        gil=first["gil"],
        positions=args.positions,
        repeat=args.repeat,
        docs=len(paths),
        serial_wall=serial_wall,
        merge_share=merge_share,
    )
    print(render_markdown(meta, rows))
    if fingerprint is not None:
        print(
            f"\nCheck: every cell produced the same index "
            f"(documents {fingerprint[0]}, terms {fingerprint[1]}, tokens {fingerprint[2]}, "
            f"«the» {fingerprint[3]})."
        )

    out: Path = args.out or Path(f"docs/benchmarks/bench_{args.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResults saved to {out}", file=sys.stderr)
    return 0


def render_main(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta: Meta = data["meta"]
    rows: list[Row] = data["rows"]
    print(render_markdown(meta, rows))
    return 0


def child_main(args: argparse.Namespace) -> int:
    run = measure(args.corpus, args.executor, int(args.workers), args.chunks, args.positions)
    print(json.dumps(run))
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parallel indexing benchmark.")
    parser.add_argument(
        "corpus", type=Path, nargs="?", help="directory with .txt files (e.g. data/raw)"
    )
    parser.add_argument(
        "--tag", default="gil", help="run label used in the file name and on the chart"
    )
    parser.add_argument(
        "--out", type=Path, help="JSON output (default: docs/benchmarks/bench_<tag>.json)"
    )
    parser.add_argument("--repeat", type=int, default=3, help="repetitions per cell")
    parser.add_argument("--workers", default="1,2,4,8", help="comma-separated worker counts")
    parser.add_argument("--executors", default="serial,threads,processes")
    parser.add_argument("--chunks", type=int, help="number of chunks (default: workers)")
    parser.add_argument("--positions", action="store_true", help="build the index with positions")
    parser.add_argument(
        "--render", type=Path, metavar="JSON", help="only print the table from a JSON file"
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--executor", default="serial", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.render is not None:
        return render_main(args.render)
    if args.corpus is None:
        parser.error("a corpus directory is required")
    if args.child:
        return child_main(args)
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
