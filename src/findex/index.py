"""Index building: serial and parallel.

A parallel build has two phases:

  * ``build_partial`` indexes one chunk of the corpus and returns a ``PartialIndex``.
    It is a module-level function, so it can be sent to another process (pickle
    sends only its name, not its code). Workers receive file PATHS, not text
    that was already read: each worker reads its own files.
  * ``merge`` concatenates partial indexes into one ``Index``. It runs in one
    process, so this part of the work is not sped up by workers.

So that partial indexes can be merged by plain concatenation, every chunk gets
its own ``doc_id`` range up front (see ``plan_chunks``).
"""

import logging
import multiprocessing
import os
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import (
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
)
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, get_args

from findex.corpus import Document, iter_documents_with_meta, load_document
from findex.models import DocMeta, Index, Posting
from findex.timing import timed
from findex.tokens import tokenize

log = logging.getLogger(__name__)

ExecutorName = Literal["serial", "threads", "processes"]
EXECUTOR_NAMES: tuple[str, ...] = get_args(ExecutorName)


@dataclass(slots=True)
class PartialIndex:
    """Index of one corpus chunk. Its doc_ids are a range assigned up front.

    ``worker_pid`` and ``worker_cpu`` are for measurements: which process built
    it and how much CPU time that process has used in total (so a benchmark
    can sum the CPU time of all workers).
    """

    postings: dict[str, list[Posting]]
    doc_meta: dict[int, DocMeta]
    worker_pid: int = 0
    worker_cpu: float = 0.0


@dataclass(frozen=True, slots=True)
class Chunk:
    """A corpus chunk: file paths and the doc_id of the first one."""

    first_doc_id: int
    paths: tuple[Path, ...]


def partial_from_documents(
    docs: Iterable[Document], first_doc_id: int = 0, positions: bool = False
) -> PartialIndex:
    """Pure logic: documents -> partial postings. No file I/O here.

    doc_ids start at ``first_doc_id``. Postings of every term are appended in
    document order, so they are sorted by doc_id without an explicit sort.
    """
    postings: defaultdict[str, list[Posting]] = defaultdict(list)
    doc_meta: dict[int, DocMeta] = {}

    for doc_id, doc in enumerate(docs, start=first_doc_id):
        term_freq_in_doc: defaultdict[str, int] = defaultdict(int)
        term_positions: defaultdict[str, list[int]] = defaultdict(list)
        token_count = 0
        for token in tokenize(doc.text):
            term_freq_in_doc[token] += 1
            if positions:
                term_positions[token].append(token_count)  # token number in the document
            token_count += 1

        doc_meta[doc_id] = DocMeta(doc_id=doc_id, path=doc.path, length=token_count)
        log.debug("doc %d %s: %d tokens", doc_id, doc.path.name, token_count)

        for term, freq in term_freq_in_doc.items():
            where = tuple(term_positions[term]) if positions else ()
            postings[term].append(Posting(doc_id=doc_id, freq=freq, positions=where))

    return PartialIndex(dict(postings), doc_meta)


def build_partial(
    paths: Sequence[Path], first_doc_id: int = 0, positions: bool = False
) -> PartialIndex:
    """Index files ``paths`` with doc_ids ``first_doc_id``, ``first_doc_id + 1``, ...

    A module-level function taking only plain data (paths, numbers), so it can be
    sent to another process. Documents are read one at a time, not all at once.
    """
    part = partial_from_documents(
        (load_document(path) for path in paths), first_doc_id=first_doc_id, positions=positions
    )
    part.worker_pid = os.getpid()
    # process_time is the CPU time of this process since it started (imports included):
    # this way the benchmark also shows the cost of starting a worker.
    part.worker_cpu = time.process_time()
    return part


def merge(parts: Iterable[PartialIndex]) -> Index:
    """Merge partial indexes into one.

    doc_id ranges must not overlap: parts are ordered by their first doc_id,
    and then the posting lists of every term are simply appended one after
    another and stay sorted. Overlapping ranges raise ValueError.

    Posting lists of the first parts move into the result without copying,
    so partial indexes must not be used after merge.
    """
    ordered = sorted((p for p in parts if p.doc_meta), key=lambda p: min(p.doc_meta))
    postings: dict[str, list[Posting]] = {}
    doc_meta: dict[int, DocMeta] = {}
    last_doc_id = -1

    for part in ordered:
        first = min(part.doc_meta)
        if first <= last_doc_id:
            raise ValueError(
                f"doc_id ranges overlap: a part starts at {first}, "
                f"but the previous one reached {last_doc_id}"
            )
        last_doc_id = max(part.doc_meta)
        doc_meta.update(part.doc_meta)
        for term, plist in part.postings.items():
            existing = postings.get(term)
            if existing is None:
                postings[term] = plist
            else:
                existing.extend(plist)

    index = Index(postings, doc_meta)
    log.info("merge: %d documents, %d terms", index.num_docs, len(index))
    return index


def index_documents(docs: Iterable[Document], positions: bool = False) -> Index:
    """Pure index-building logic: takes documents, returns an Index.

    There is no file I/O or printing here, so it is easy to test on small
    in-memory strings ("hoist your I/O"). It takes an Iterable, so documents
    can be streamed one at a time.
    """
    part = partial_from_documents(docs, first_doc_id=0, positions=positions)
    index = Index(part.postings, part.doc_meta)
    log.info("indexed %d documents, %d terms", index.num_docs, len(index))
    return index


@timed
def build_index(corpus_dir: Path, positions: bool = False) -> Index:
    """Thin wrapper: reads a directory from disk and feeds the documents to index_documents."""
    return index_documents(iter_documents_with_meta(corpus_dir), positions=positions)


def plan_chunks(
    paths: Sequence[Path], parts: int, sizes: Sequence[int] | None = None
) -> list[Chunk]:
    """Split files into ``parts`` contiguous chunks of roughly equal size in bytes.

    A chunk is contiguous (consecutive files), so its doc_id range is simply the
    positions of those files in the sorted list. Sizes come from ``stat``: file
    contents are not read. There are never more chunks than files, and none is empty.
    """
    count = len(paths)
    if count == 0:
        return []
    parts = max(1, min(parts, count))
    if sizes is None:
        sizes = [path.stat().st_size for path in paths]
    total = sum(sizes) or count

    chunks: list[Chunk] = []
    start = 0
    acc = 0
    for i, size in enumerate(sizes):
        acc += size
        done = len(chunks)
        if done == parts - 1:
            break
        items_left = count - i - 1
        chunks_left = parts - done - 1
        reached_share = acc >= total * (done + 1) / parts
        # A cut is allowed only if enough files remain for the remaining chunks;
        # if there are exactly as many files as chunks left, a cut is mandatory.
        if items_left == chunks_left or (reached_share and items_left > chunks_left):
            chunks.append(Chunk(first_doc_id=start, paths=tuple(paths[start : i + 1])))
            start = i + 1
    chunks.append(Chunk(first_doc_id=start, paths=tuple(paths[start:])))
    return chunks


def build_chunk(chunk: Chunk, positions: bool) -> PartialIndex:
    """One worker's job. A separate module-level function so that it can be pickled."""
    return build_partial(chunk.paths, chunk.first_doc_id, positions)


def _make_pool(kind: Literal["threads", "processes"], workers: int) -> Executor:
    if kind == "threads":
        return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="findex")
    # Explicit spawn: it is the default on Windows and macOS anyway, and on Linux it makes
    # behaviour the same everywhere. A worker starts a fresh interpreter and imports the module
    # again, so the program entry point must be guarded by `if __name__ == "__main__"`.
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def map_in_executor[A, R](
    fn: Callable[[A], R],
    items: Sequence[A],
    *,
    workers: int,
    executor: ExecutorName,
    on_done: Callable[[int], None] | None = None,
) -> list[R]:
    """Run ``fn`` for every item; results come back in the order of ``items``.

    Three backends with the same behaviour: a plain loop, threads, processes. If
    any task fails, the exception is raised right away (for processes with the
    remote worker traceback in the cause chain), pending tasks are
    cancelled, and the program does not hang.
    """
    if executor == "serial":
        results: list[R] = []
        for i, item in enumerate(items):
            results.append(fn(item))
            if on_done is not None:
                on_done(i)
        return results

    with _make_pool(executor, workers) as pool:
        futures: list[Future[R]] = [pool.submit(fn, item) for item in items]
        position = {future: i for i, future in enumerate(futures)}
        try:
            for future in as_completed(futures):
                future.result()  # if a worker failed, the exception is raised here
                if on_done is not None:
                    on_done(position[future])
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return [future.result() for future in futures]


def build_partials(
    plan: Sequence[Chunk],
    *,
    positions: bool = False,
    workers: int = 1,
    executor: ExecutorName = "serial",
    on_chunk_done: Callable[[Chunk], None] | None = None,
) -> list[PartialIndex]:
    """Phase 1: partial indexes for every chunk of the plan (the parallel part)."""

    def done(i: int) -> None:
        if on_chunk_done is not None:
            on_chunk_done(plan[i])

    return map_in_executor(
        partial(build_chunk, positions=positions),
        plan,
        workers=workers,
        executor=executor,
        on_done=done,
    )


def worker_cpu_seconds(parts: Iterable[PartialIndex]) -> float:
    """Total CPU time of worker PROCESSES (excluding the current process).

    Every worker reports its accumulated process_time after each chunk;
    for each process the largest (latest) value is taken.
    """
    me = os.getpid()
    latest: dict[int, float] = {}
    for part in parts:
        if part.worker_pid != me:
            latest[part.worker_pid] = max(latest.get(part.worker_pid, 0.0), part.worker_cpu)
    return sum(latest.values())


def build_index_parallel(
    paths: Sequence[Path],
    *,
    positions: bool = False,
    workers: int = 1,
    executor: ExecutorName = "serial",
    chunks: int | None = None,
    on_chunk_done: Callable[[Chunk], None] | None = None,
) -> Index:
    """plan_chunks -> build_partials (parallel) -> merge (serial).

    By default there are as many chunks as workers (one for ``serial``).
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    wanted = chunks if chunks is not None else (1 if executor == "serial" else workers)
    plan = plan_chunks(paths, wanted)
    log.info("executor=%s workers=%d chunks=%d files=%d", executor, workers, len(plan), len(paths))
    parts = build_partials(
        plan, positions=positions, workers=workers, executor=executor, on_chunk_done=on_chunk_done
    )
    return merge(parts)
