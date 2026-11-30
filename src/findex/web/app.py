"""FastAPI application: lifespan, JSON and HTML routes, error handling.

Run with `findex serve` (or `uvicorn findex.web.app:create_app --factory`).
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import text

from findex.db.repository import SearchLogRepository
from findex.db.session import SessionFactory, make_engine, make_session_factory, session_scope
from findex.db.sync import IndexSynchronizer
from findex.live import SearchSnapshot
from findex.models import Index
from findex.query import QueryError
from findex.ranking import ScorerName
from findex.semantic import Embedder, FastEmbedder, SemanticError, SemanticIndex
from findex.serialize import load_index
from findex.stats import IndexStats, index_stats
from findex.store import FileStore
from findex.vectorized import vectors_for
from findex.web import bench_routes
from findex.web.deps import IndexDep, SemanticDep, SnapshotDep
from findex.web.routers import analytics, documents
from findex.web.schemas import (
    DocumentResponse,
    HealthResponse,
    SearchHit,
    SearchResponse,
    StatsResponse,
    TermCount,
)
from findex.web.service import (
    Mode,
    SemanticUnavailableError,
    highlight,
    plain_snippet,
    run_search_mode,
)
from findex.web.settings import Settings

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
templates.env.filters["highlight"] = highlight


@lru_cache(maxsize=1)
def _stats(index: Index) -> IndexStats:
    """Statistics are computed once per index: walking the whole index is too expensive per request."""
    return index_stats(index, top=10)


async def _log_search(
    factory: SessionFactory, query: str, mode: str, scorer: str, total: int, took_ms: float
) -> None:
    """Background task: store a search for analytics. A database problem must never break search,
    so errors are only logged."""
    try:
        async with session_scope(factory) as session:
            await SearchLogRepository(session).add(query, mode, scorer, total, took_ms)
    except Exception:
        log.warning("could not store search query in the database", exc_info=True)


def _schedule_search_log(
    request: Request,
    tasks: BackgroundTasks,
    query: str,
    mode: str,
    scorer: str,
    page: int,
    total: int,
    took_ms: float,
) -> None:
    factory: SessionFactory | None = getattr(request.app.state, "db", None)
    # Only the first page counts as a search; further pages are pagination of the same search.
    if factory is not None and page == 1:
        tasks.add_task(_log_search, factory, query, mode, scorer, total, took_ms)


def create_app(
    settings: Settings | None = None,
    embedder_factory: Callable[[], Embedder] | None = None,
) -> FastAPI:
    # Settings() reads the environment; invalid configuration fails right here with ValidationError.
    settings = settings or Settings()  # pyright: ignore[reportCallIssue]
    logging.getLogger("findex").setLevel(settings.log_level.upper())
    if not logging.getLogger().handlers:
        logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    def load_file_snapshot(app: FastAPI) -> None:
        assert settings.index_path is not None  # guaranteed by Settings validation
        index = load_index(settings.index_path)
        log.info("index loaded: %s", index)
        vectors_for(index)
        store = FileStore(index, settings.corpus_dir)
        warm_started = time.perf_counter()
        warmed = store.warm()
        log.info("tokenized %d documents in %.1f s", warmed, time.perf_counter() - warm_started)
        app.state.snapshot = SearchSnapshot(index, store)

    def load_semantic(app: FastAPI) -> None:
        if settings.embeddings_path is None:
            return
        if settings.index_source == "database":
            # Vectors are computed offline for a fixed corpus; their ids would not match database ids.
            log.warning("semantic search is disabled with INDEX_SOURCE=database")
            return
        try:
            sem = SemanticIndex.load(settings.embeddings_path)
            embedder = (
                embedder_factory()
                if embedder_factory is not None
                else FastEmbedder(sem.model, settings.embedding_cache)
            )
        except SemanticError as error:
            # Without vectors the service keeps running: keyword mode works, semantic returns 400.
            log.error("semantic search disabled: %s", error)
        else:
            app.state.semantic, app.state.embedder = sem, embedder
            log.info("vectors: %d chunks, model %s", len(sem), sem.model)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.started_at = time.monotonic()
        app.state.db = None
        app.state.sync = None
        app.state.semantic = None
        app.state.embedder = None
        engine = None
        factory: SessionFactory | None = None
        poller: asyncio.Task[None] | None = None
        if settings.database_url:
            # The engine connects lazily: in file mode the service starts even if the database is down.
            engine = make_engine(settings.database_url)
            app.state.db = factory = make_session_factory(engine)
            log.info("database configured: %s", engine.url.render_as_string(hide_password=True))
        try:
            if settings.index_source == "file":
                load_file_snapshot(app)
            else:
                assert factory is not None  # guaranteed by Settings validation
                sync = IndexSynchronizer(
                    factory, on_change=lambda snap: setattr(app.state, "snapshot", snap)
                )
                await sync.load()  # fail fast: without documents there is nothing to serve
                app.state.sync = sync
                poller = asyncio.create_task(sync.run(settings.index_sync_interval))
            load_semantic(app)
            yield
        finally:
            # shutdown: SIGTERM -> uvicorn -> this block
            if poller is not None:
                poller.cancel()
                with suppress(asyncio.CancelledError):
                    await poller
            if engine is not None:
                await engine.dispose()

    app = FastAPI(title="findex", version="1.2.0", lifespan=lifespan)
    app.state.settings = settings
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    if settings.enable_bench_routes:
        app.include_router(bench_routes.router)
    app.include_router(documents.router)
    app.include_router(analytics.router)

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid.uuid4().hex[:8]
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:

        rid = getattr(request.state, "request_id", "-")
        log.error("unhandled exception [%s] %s", rid, request.url.path, exc_info=exc)
        return JSONResponse({"detail": "Internal Server Error", "request_id": rid}, status_code=500)

    @app.get("/search", response_model=SearchResponse)
    def search(
        request: Request,
        background_tasks: BackgroundTasks,
        snapshot: SnapshotDep,
        semantic: SemanticDep,
        q: Annotated[str, Query(min_length=1, max_length=200)],
        k: Annotated[int, Query(ge=1, le=100)] = 10,
        page: Annotated[int, Query(ge=1, le=1000)] = 1,
        scorer: ScorerName = "bm25",
        mode: Mode = "keyword",
    ) -> SearchResponse:
        try:
            result = run_search_mode(
                snapshot.index, snapshot.store, q, k, page, scorer, mode, semantic
            )
        except (QueryError, SemanticUnavailableError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        _schedule_search_log(
            request, background_tasks, q, mode, scorer, page, result.total, result.took_ms
        )
        return SearchResponse(
            query=q,
            mode=mode,
            total=result.total,
            page=page,
            k=k,
            took_ms=round(result.took_ms, 2),
            results=[
                SearchHit(
                    doc_id=h.doc_id,
                    title=h.title,
                    score=round(h.score, 6),
                    snippet=plain_snippet(h.snippet),
                )
                for h in result.hits
            ],
        )

    @app.get("/docs/{doc_id}", response_model=DocumentResponse)
    def get_document(doc_id: int, snapshot: SnapshotDep) -> DocumentResponse:
        index, store = snapshot.index, snapshot.store
        if doc_id not in index.doc_ids():
            raise HTTPException(status_code=404, detail=f"document {doc_id} not found")
        return DocumentResponse(
            doc_id=doc_id,
            title=store.title(doc_id),
            length=index.doc_length(doc_id),
            text=store.text(doc_id),
        )

    @app.get("/stats", response_model=StatsResponse)
    def stats(index: IndexDep, request: Request) -> StatsResponse:
        s = _stats(index)
        started: float = getattr(request.app.state, "started_at", time.monotonic())
        return StatsResponse(
            doc_count=s["doc_count"],
            token_count=s["token_count"],
            vocab_size=s["vocab_size"],
            avg_doc_length=s["avg_doc_length"],
            has_positions=s["has_positions"],
            top_terms=[TermCount(term=t, count=c) for t, c in s["top_terms"]],
            uptime_s=round(time.monotonic() - started, 1),
        )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request, index: IndexDep) -> HealthResponse:
        # Getting the index at all is the check: without one, the dependency already returned 503.
        status = "ok" if len(index) > 0 else "empty"
        factory: SessionFactory | None = getattr(request.app.state, "db", None)
        if factory is None:
            return HealthResponse(status=status, database="disabled")
        try:
            async with factory() as session:
                await session.execute(text("SELECT 1"))
        except Exception:
            log.warning("database health check failed", exc_info=True)
            return HealthResponse(status=status, database="unavailable")
        return HealthResponse(status=status, database="ok")

    @app.get("/", response_class=HTMLResponse)
    def home(
        request: Request,
        background_tasks: BackgroundTasks,
        snapshot: SnapshotDep,
        semantic: SemanticDep,
        q: str = "",
        page: Annotated[int, Query(ge=1, le=1000)] = 1,
        scorer: ScorerName = "bm25",
        mode: Mode = "keyword",
    ) -> HTMLResponse:
        per_page = 10
        context: dict[str, object] = {
            "q": q,
            "scorer": scorer,
            "mode": mode,
            "has_semantic": semantic is not None,
            "page": page,
            "searched": False,
        }
        if q.strip():
            context["searched"] = True
            try:
                result = run_search_mode(
                    snapshot.index, snapshot.store, q, per_page, page, scorer, mode, semantic
                )
            except (QueryError, SemanticUnavailableError) as error:
                context["error"] = str(error)
            else:
                _schedule_search_log(
                    request, background_tasks, q, mode, scorer, page, result.total, result.took_ms
                )
                context.update(
                    total=result.total,
                    took_ms=round(result.took_ms, 1),
                    hits=result.hits,
                    has_next=page * per_page < result.total,
                )
        return templates.TemplateResponse(request, "index.html", context)

    @app.get("/doc/{doc_id}", response_class=HTMLResponse)
    def doc_page(request: Request, doc_id: int, snapshot: SnapshotDep, q: str = "") -> HTMLResponse:
        if doc_id not in snapshot.index.doc_ids():
            raise HTTPException(status_code=404, detail=f"document {doc_id} not found")
        title, text = snapshot.store.title(doc_id), snapshot.store.text(doc_id)
        context = {"doc_id": doc_id, "title": title, "text": text, "q": q}
        return templates.TemplateResponse(request, "doc.html", context)

    return app
