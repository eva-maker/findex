import asyncio
import json
import logging
import os
import sys
import time
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Final, NoReturn

import httpx
import typer
from rich.console import Console
from rich.live import Live
from rich.progress import Progress
from rich.table import Table
from rich.text import Text
from sqlalchemy.exc import SQLAlchemyError

from findex.corpus import list_document_paths, read_document, unpack_jsonl
from findex.crawler.crawl import DEFAULT_CONTACT, CrawlStats, make_user_agent
from findex.crawler.display import render_stats
from findex.crawler.runner import CrawlSettings, run_crawl
from findex.crawler.urls import canonicalize
from findex.index import Chunk, ExecutorName, build_index_parallel
from findex.query import QueryError
from findex.ranking import ScorerName, make_scorer, matching_ids, search
from findex.semantic import (
    DEFAULT_MODEL,
    FastEmbedder,
    SemanticError,
    SemanticIndex,
    build_semantic_index,
)
from findex.serialize import IndexLoadError, open_index, save_index
from findex.snippets import make_snippet
from findex.stats import index_stats
from findex.store import FileStore
from findex.web.service import SemanticUnavailableError, run_search_mode

log = logging.getLogger(__name__)

app = typer.Typer(
    help="findex — full-text search over a text corpus: indexing, ranked search, statistics.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

# Data goes to stdout, diagnostics and progress to stderr.
out = Console()
err = Console(stderr=True)

# Highlight marker in snippets: a character that never occurs in texts, so it is not
# confused with ordinary asterisks (Gutenberg uses them).
_MARK = "\x00"


class ScorerChoice(StrEnum):
    bm25 = "bm25"
    tfidf = "tfidf"

    def as_name(self) -> ScorerName:
        return "bm25" if self is ScorerChoice.bm25 else "tfidf"


class ModeChoice(StrEnum):
    keyword = "keyword"
    semantic = "semantic"
    hybrid = "hybrid"


class ExecutorChoice(StrEnum):
    serial = "serial"
    threads = "threads"
    processes = "processes"

    def as_name(self) -> ExecutorName:
        match self:
            case ExecutorChoice.serial:
                return "serial"
            case ExecutorChoice.threads:
                return "threads"
            case ExecutorChoice.processes:
                return "processes"


DEFAULT_WORKERS_CAP: Final = 4


def default_workers() -> int:
    return min(DEFAULT_WORKERS_CAP, os.cpu_count() or 1)


def configure_logging(verbosity: int) -> None:
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
    package_logger = logging.getLogger("findex")
    for handler in list(package_logger.handlers):
        package_logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    package_logger.addHandler(handler)
    package_logger.setLevel(level)


def fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)


def _version_callback(show: bool) -> None:
    if show:
        try:
            typer.echo(f"findex {version('findex')}")
        except PackageNotFoundError:
            typer.echo("findex (unknown version: package is not installed)")
        raise typer.Exit()


@app.callback()
def root(
    verbose: Annotated[
        int,
        typer.Option(
            "--verbose",
            "-v",
            count=True,
            help="-v for INFO, -vv for DEBUG (logs go to stderr).",
        ),
    ] = 0,
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    configure_logging(verbose)


@app.command("index")
def index_command(
    corpus: Annotated[
        Path,
        typer.Argument(
            help="Directory with .txt documents, or a .jsonl file produced by findex crawl."
        ),
    ],
    out_path: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output file (.json for JSON, otherwise pickle)."),
    ] = Path("index.bin"),
    positions: Annotated[
        bool,
        typer.Option("--positions", help="Store word positions (needed for phrase queries)."),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, help="Index only the first N documents."),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers",
            "-w",
            min=1,
            help="Number of threads or processes (default: min(4, CPU count); ignored for serial).",
        ),
    ] = None,
    executor: Annotated[
        ExecutorChoice,
        typer.Option(
            "--executor", help="serial: one loop, threads: thread pool, processes: process pool."
        ),
    ] = ExecutorChoice.processes,
    chunks: Annotated[
        int | None,
        typer.Option(
            "--chunks", min=1, help="Number of chunks to split the corpus into (default: workers)."
        ),
    ] = None,
    pages_dir: Annotated[
        Path | None,
        typer.Option(
            "--pages-dir", help="Where to unpack pages from .jsonl (default: next to it)."
        ),
    ] = None,
) -> None:
    """Build an index from a directory of texts (or crawler JSONL) and save it to a file."""
    if corpus.is_file() and corpus.suffix == ".jsonl":
        # Indexing runs outside the event loop and outside the crawler: first unpack pages into
        # .txt files (what search and snippets expect), then build in parallel as usual.
        target = pages_dir if pages_dir is not None else corpus.with_name(corpus.stem + "_pages")
        count = unpack_jsonl(corpus, target)
        err.print(f"Unpacked {count} pages from {corpus} into {target}")
        corpus = target
    if not corpus.is_dir():
        fail(f"directory not found: {corpus}")
    paths = list_document_paths(corpus)
    if not paths:
        fail(f"no .txt files in {corpus}")
    if limit is not None:
        paths = paths[:limit]

    if executor is ExecutorChoice.serial and workers is not None and workers > 1:
        log.warning("--workers %d is ignored: the serial executor runs in one loop", workers)
    worker_count = workers if workers is not None else default_workers()

    start = time.perf_counter()
    # Progress bar on stderr: advances per finished chunk (each worker reads its own files).
    with Progress(console=err, transient=True) as progress:
        task = progress.add_task("Indexing", total=len(paths))

        def advance(chunk: Chunk) -> None:
            progress.advance(task, len(chunk.paths))

        index = build_index_parallel(
            paths,
            positions=positions,
            workers=worker_count,
            executor=executor.as_name(),
            chunks=chunks,
            on_chunk_done=advance,
        )
    try:
        save_index(index, out_path)
    except OSError as error:
        fail(f"cannot write {out_path}: {error.strerror or error}")

    elapsed = time.perf_counter() - start
    out.print(f"{index}  ->  {out_path}  ({elapsed:.1f} s)")


def _snippet_text(snippet: str) -> Text:
    text = Text()
    for i, part in enumerate(snippet.split(_MARK)):
        text.append(part, style="bold yellow" if i % 2 else None)
    return text


@app.command("search")
def search_command(
    index_path: Annotated[Path, typer.Argument(help="Index file.")],
    query: Annotated[str, typer.Argument(help='Query, e.g. "war AND NOT peace" or "old man".')],
    k: Annotated[int, typer.Option("--k", "-k", min=1, help="Number of results.")] = 10,
    scorer: Annotated[
        ScorerChoice, typer.Option("--scorer", help="Ranking formula.")
    ] = ScorerChoice.bm25,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="JSON lines on stdout (for pipes) instead of a table."),
    ] = False,
    mode: Annotated[
        ModeChoice,
        typer.Option("--mode", help="keyword: by words, semantic: by meaning, hybrid: both."),
    ] = ModeChoice.keyword,
    embeddings: Annotated[
        Path,
        typer.Option("--embeddings", help="Embeddings file (created by `findex embed`)."),
    ] = Path("embeddings.npz"),
) -> None:
    """Ranked search over a saved index."""
    try:
        with open_index(index_path) as index:
            rows: list[tuple[int, float, int, Path, str]] = []
            if mode is ModeChoice.keyword:
                results = search(index, query, scorer=make_scorer(scorer.as_name()), k=k)
                terms, _matched = matching_ids(index, query)
                for rank, result in enumerate(results, start=1):
                    path = index.doc(result.doc_id).path
                    mark = "" if as_json else _MARK
                    snippet = make_snippet(read_document(path), terms, mark=mark)
                    rows.append((rank, result.score, result.doc_id, path, snippet))
            else:
                sem = SemanticIndex.load(embeddings)
                pair = (sem, FastEmbedder(sem.model))
                page = run_search_mode(
                    index, FileStore(index, None), query, k, 1, scorer.as_name(), mode.value, pair
                )
                for rank, hit in enumerate(page.hits, start=1):
                    snippet = hit.snippet.replace(_MARK, "") if as_json else hit.snippet
                    rows.append((rank, hit.score, hit.doc_id, index.doc(hit.doc_id).path, snippet))
    except (IndexLoadError, QueryError, SemanticError, SemanticUnavailableError) as error:
        fail(str(error))
    except OSError as error:
        fail(f"cannot read file: {error.filename or error}")

    if as_json:
        for rank, score, doc_id, path, snippet in rows:
            record = {
                "rank": rank,
                "score": round(score, 6),
                "doc_id": doc_id,
                "title": path.stem,
                "path": str(path),
                "snippet": snippet,
            }
            typer.echo(json.dumps(record))  # ensure_ascii by default: safe for any terminal
        return

    if not rows:
        log.info("nothing found for %r", query)
        out.print("Nothing found.")
        return
    label = scorer.value if mode is ModeChoice.keyword else mode.value
    table = Table(title=f"{query!r}  ({label})", title_justify="left")
    table.add_column("#", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Document")
    table.add_column("Snippet", overflow="fold")
    for rank, score, _doc_id, path, snippet in rows:
        table.add_row(str(rank), f"{score:.3f}", path.stem, _snippet_text(snippet))
    out.print(table)


@app.command("embed")
def embed_command(
    index_path: Annotated[Path, typer.Argument(help="Index file.")],
    corpus: Annotated[
        Path | None,
        typer.Option(
            "--corpus", help="Directory with .txt files (if paths in the index are outdated)."
        ),
    ] = None,
    out_path: Annotated[
        Path, typer.Option("--out", "-o", help="Output file for the vectors (.npz).")
    ] = Path("embeddings.npz"),
    model: Annotated[str, typer.Option("--model", help="fastembed model.")] = DEFAULT_MODEL,
    cache: Annotated[
        Path | None, typer.Option("--cache", help="Where to cache the downloaded model.")
    ] = None,
) -> None:
    """Compute chunk embeddings for semantic search (slow, once per corpus)."""
    start = time.perf_counter()
    try:
        with open_index(index_path) as index:
            err.print(f"Loading model {model} (the first run downloads ~90 MB)…")
            embedder = FastEmbedder(model, cache)
            sem = build_semantic_index(index, corpus, embedder, model=model)
        sem.save(out_path)
    except (IndexLoadError, SemanticError) as error:
        fail(str(error))
    except OSError as error:
        fail(f"cannot read/write file: {error.filename or error}")
    size = out_path.stat().st_size / 2**20
    out.print(
        f"{len(sem)} chunks -> {out_path} ({size:.1f} MB, {time.perf_counter() - start:.0f} s)"
    )


@app.command("stats")
def stats_command(
    index_path: Annotated[Path, typer.Argument(help="Index file.")],
    top: Annotated[
        int, typer.Option("--top", min=1, help="Number of most frequent terms to show.")
    ] = 10,
) -> None:
    """Show index statistics."""
    try:
        with open_index(index_path) as index:
            stats = index_stats(index, top=top)
    except IndexLoadError as error:
        fail(str(error))

    summary = Table(show_header=False, box=None)
    summary.add_row("Documents", f"{stats['doc_count']:,}")
    summary.add_row("Tokens", f"{stats['token_count']:,}")
    summary.add_row("Unique terms", f"{stats['vocab_size']:,}")
    summary.add_row("Average document length", f"{stats['avg_doc_length']:,.0f}")
    summary.add_row("Word positions", "yes" if stats["has_positions"] else "no")
    out.print(summary)

    top_table = Table(title=f"Top {top} terms")
    top_table.add_column("Term")
    top_table.add_column("Count", justify="right")
    for term, count in stats["top_terms"]:
        top_table.add_row(term, f"{count:,}")
    out.print(top_table)


# Transport override for tests; None in real runs (real network).
_test_transport: httpx.AsyncBaseTransport | None = None


def _attach_crawl_log(path: Path, debug: bool) -> logging.Handler:
    """crawl.log: the status of every URL (logger findex.crawler.access) plus retries and warnings.

    With --debug it also receives asyncio warnings about callbacks that blocked the loop (>100 ms).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    for name in ("findex.crawler", "asyncio") if debug else ("findex.crawler",):
        target = logging.getLogger(name)
        target.addHandler(handler)
        target.setLevel(logging.DEBUG if name == "asyncio" else logging.INFO)
    logging.getLogger("findex.crawler").propagate = False  # keep the live display on stderr clean
    return handler


def _detach_crawl_log(handler: logging.Handler) -> None:
    for name in ("findex.crawler", "asyncio"):
        logging.getLogger(name).removeHandler(handler)
    logging.getLogger("findex.crawler").propagate = True
    handler.close()


@app.command("crawl")
def crawl_command(
    seed: Annotated[str, typer.Argument(help="Start URL, e.g. http://127.0.0.1:8000/.")],
    max_pages: Annotated[
        int, typer.Option("--max-pages", min=1, help="Maximum number of pages.")
    ] = 500,
    concurrency: Annotated[
        int, typer.Option("--concurrency", "-c", min=1, help="Concurrent requests.")
    ] = 10,
    per_host: Annotated[
        int, typer.Option("--per-host", min=1, help="Concurrent requests per host.")
    ] = 2,
    out_path: Annotated[
        Path, typer.Option("--out", "-o", help="Output JSONL file with pages.")
    ] = Path("data/crawl.jsonl"),
    delay: Annotated[
        float,
        typer.Option("--delay", min=0.0, help="Minimum delay between requests to one host, s."),
    ] = 0.25,
    timeout: Annotated[
        float, typer.Option("--timeout", min=0.1, help="Request timeout, s.")
    ] = 10.0,
    domain: Annotated[
        list[str] | None,
        typer.Option("--domain", help="Allowed domain (repeatable; default: the seed host)."),
    ] = None,
    log_file: Annotated[
        Path, typer.Option("--log-file", help="Log file with the status of every URL.")
    ] = Path("crawl.log"),
    contact: Annotated[
        str, typer.Option("--contact", help="Contact URL for the User-Agent.")
    ] = DEFAULT_CONTACT,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="asyncio debug mode: warns when the event loop is blocked."),
    ] = False,
) -> None:
    """Crawl a site asynchronously (politely), appending pages to JSONL as they arrive."""
    if canonicalize(seed) is None:
        fail(f"not an http(s) URL: {seed}")
    settings = CrawlSettings(
        seeds=(seed,),
        max_pages=max_pages,
        concurrency=concurrency,
        per_host=per_host,
        allowed_domains=domain,
        delay=delay,
        timeout=timeout,
        user_agent=make_user_agent(contact),
    )
    stats = CrawlStats()
    handler = _attach_crawl_log(log_file, debug)
    written = 0
    try:
        with Live(
            render_stats(stats, max_pages),
            console=err,
            refresh_per_second=4,
            transient=True,  # the live display disappears after the crawl; the summary follows
            get_renderable=lambda: render_stats(stats, max_pages),
        ):
            written = asyncio.run(
                run_crawl(settings, out_path, stats, transport=_test_transport), debug=debug
            )
    except KeyboardInterrupt:
        err.print(f"Interrupted. {out_path} keeps {stats.fetched} pages (written line by line).")
        raise typer.Exit(code=130) from None
    except OSError as error:
        fail(f"cannot write {out_path}: {error.strerror or error}")
    finally:
        _detach_crawl_log(handler)

    out.print(
        f"Fetched {written} pages in {stats.elapsed:.1f} s ({stats.pages_per_second:.1f} pages/s), "
        f"errors: {stats.errors}, retries: {stats.retries}  ->  {out_path}  (log: {log_file})"
    )


@app.command("serve")
def serve_command(
    index_path: Annotated[
        Path | None,
        typer.Option("--index", help="Index file (or the INDEX_PATH environment variable)."),
    ] = None,
    corpus_dir: Annotated[
        Path | None,
        typer.Option("--corpus", help="Directory with .txt files for snippets (or CORPUS_DIR)."),
    ] = None,
    host: Annotated[
        str, typer.Option("--host", help="Use 0.0.0.0 to listen on all interfaces.")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8000,
    workers: Annotated[
        int, typer.Option("--workers", "-w", min=1, help="Number of uvicorn worker processes.")
    ] = 1,
) -> None:
    """Run the web server: API docs at /docs, search page at /."""
    import uvicorn  # heavy import, needed only by this command

    # Settings are passed through the environment so that --workers child processes see them too.
    if index_path is not None:
        os.environ["INDEX_PATH"] = str(index_path)
    if corpus_dir is not None:
        os.environ["CORPUS_DIR"] = str(corpus_dir)
    from_database = os.environ.get("INDEX_SOURCE") == "database"
    if not from_database and "INDEX_PATH" not in os.environ and not Path(".env").is_file():
        fail("set --index or the INDEX_PATH environment variable (or INDEX_SOURCE=database)")
    # factory=True: uvicorn calls create_app() in every worker process.
    uvicorn.run("findex.web.app:create_app", factory=True, host=host, port=port, workers=workers)


db_app = typer.Typer(
    help="Database commands (needs DATABASE_URL; run `alembic upgrade head` first)."
)
app.add_typer(db_app, name="db")


async def _import_corpus(url: str, paths: list[Path]) -> tuple[int, int]:
    from findex.db.repository import DocumentRepository, DuplicateDocumentError
    from findex.db.session import make_engine, make_session_factory, session_scope

    engine = make_engine(url)
    added = skipped = 0
    try:
        factory = make_session_factory(engine)
        async with session_scope(factory) as session:
            repo = DocumentRepository(session)
            for path in paths:
                try:
                    await repo.create(path.stem, read_document(path), source="corpus")
                except DuplicateDocumentError:
                    skipped += 1
                else:
                    added += 1
    finally:
        await engine.dispose()
    return added, skipped


@db_app.command("import")
def db_import_command(
    corpus_dir: Annotated[Path, typer.Argument(help="Directory with .txt files.")],
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", envvar="DATABASE_URL", help="PostgreSQL connection URL."),
    ] = None,
) -> None:
    """Import .txt files into the documents table. Already imported texts are skipped."""
    if not database_url:
        fail("set --database-url or the DATABASE_URL environment variable")
    if not corpus_dir.is_dir():
        fail(f"directory not found: {corpus_dir}")
    paths = list_document_paths(corpus_dir)
    try:
        added, skipped = asyncio.run(_import_corpus(database_url, paths))
    except (OSError, SQLAlchemyError) as error:
        fail(f"database error: {error}")
    err.print(f"imported {added} documents, skipped {skipped} duplicates")
