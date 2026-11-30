"""The parallel indexing benchmark (benchmarks/parallel_index.py).

The measurements themselves are not checked (they depend on the machine); the tests check
that the table is built correctly and nothing breaks on a tiny corpus.
"""

from pathlib import Path

import pytest

from benchmarks import parallel_index as parallel_benchmark
from benchmarks.parallel_index import Meta, Run, measure, render_markdown, summarize
from findex.index import ExecutorName


def fake_run(executor: str, workers: int, wall: float, merge: float = 0.1) -> Run:
    return Run(
        executor=executor,
        workers=workers,
        chunks=workers,
        wall=wall,
        build_wall=wall - merge,
        merge_wall=merge,
        cpu=wall * workers,
        worker_cpu=0.0,
        rss_mb=100.0,
        pickle_bytes=2_000_000 if executor == "processes" else 0,
        pickle_s=0.2 if executor == "processes" else 0.0,
        docs=20,
        terms=57_901,
        tokens=1_374_875,
        the_freq=84_084,
        gil=True,
    )


def test_summarize_takes_medians_and_computes_speedup() -> None:
    cells = {
        ("serial", 1): [fake_run("serial", 1, 10.0), fake_run("serial", 1, 12.0)],
        ("processes", 2): [fake_run("processes", 2, 5.0), fake_run("processes", 2, 7.0)],
        ("threads", 2): [fake_run("threads", 2, 14.0)],
    }
    rows, serial_wall, merge_share = summarize(cells)
    by_key = {(r["executor"], r["workers"]): r for r in rows}
    assert serial_wall == pytest.approx(11.0)  # median of 10 and 12
    assert by_key[("processes", 2)]["wall"] == pytest.approx(6.0)
    assert by_key[("processes", 2)]["speedup"] == pytest.approx(11.0 / 6.0)
    assert by_key[("threads", 2)]["speedup"] < 1
    assert (
        by_key[("threads", 2)]["serial_fraction"] is None
    )  # slower than the loop: f is not computed
    assert 0 < merge_share < 1


def test_karp_flatt_fraction_matches_amdahl() -> None:
    """With a 20% serial fraction, 4 workers give 1/(0.2+0.8/4) = 2.5×; f must come out as 0.2."""
    cells = {
        ("serial", 1): [fake_run("serial", 1, 10.0)],
        ("processes", 4): [fake_run("processes", 4, 4.0)],
    }
    rows, _, _ = summarize(cells)
    row = next(r for r in rows if r["executor"] == "processes")
    assert row["speedup"] == pytest.approx(2.5)
    assert row["serial_fraction"] == pytest.approx(0.2)


def test_render_markdown_has_a_row_per_cell() -> None:
    cells = {
        ("serial", 1): [fake_run("serial", 1, 10.0)],
        ("processes", 2): [fake_run("processes", 2, 6.0)],
    }
    rows, serial_wall, merge_share = summarize(cells)
    meta = Meta(
        tag="t",
        date="2026-11-02",
        cpu_model="Test CPU",
        logical_cores=8,
        python="3.14.0",
        gil=True,
        positions=False,
        repeat=3,
        docs=20,
        serial_wall=serial_wall,
        merge_share=merge_share,
    )
    table = render_markdown(meta, rows)
    assert "| serial | 1 |" in table
    assert "| processes | 2 |" in table
    assert "Test CPU" in table and "GIL enabled" in table
    assert "Data transfer between processes" in table


def test_build_grid_always_starts_with_serial() -> None:
    grid = parallel_benchmark.build_grid([1, 2], ["serial", "threads", "processes"])
    assert grid == [
        ("serial", 1),
        ("threads", 1),
        ("threads", 2),
        ("processes", 1),
        ("processes", 2),
    ]


@pytest.mark.parametrize("executor", ["serial", "threads", "processes"])
def test_measure_builds_the_same_index_everywhere(
    tiny_corpus: Path, executor: ExecutorName
) -> None:
    run = measure(tiny_corpus, executor, 2, None, positions=False)
    assert (run["docs"], run["tokens"]) == (3, 20)  # 6 + 4 + 10 tokens in the three tiny books
    # On Windows CPU time has ~15 ms resolution, so on a tiny corpus it may be 0.0.
    assert run["wall"] > 0 and run["cpu"] >= 0
