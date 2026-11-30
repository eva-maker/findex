from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from findex.db.session import SessionFactory
from findex.db.sync import IndexSynchronizer
from findex.live import SearchSnapshot
from findex.models import Index
from findex.semantic import Embedder, SemanticIndex
from findex.web.settings import Settings


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_snapshot(request: Request) -> SearchSnapshot:
    """The search snapshot for this request.

    Read once per request (FastAPI caches dependencies), so the index and the document store always
    belong together even if a background sync publishes a new snapshot meanwhile.
    """
    snapshot: SearchSnapshot | None = getattr(request.app.state, "snapshot", None)
    if snapshot is None:
        # The index is not loaded yet (or lifespan did not run): honestly answer "unavailable".
        raise HTTPException(status_code=503, detail="the index is not loaded yet")
    return snapshot


SnapshotDep = Annotated[SearchSnapshot, Depends(get_snapshot)]


def get_index(snapshot: SnapshotDep) -> Index:
    return snapshot.index


IndexDep = Annotated[Index, Depends(get_index)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_synchronizer(request: Request) -> IndexSynchronizer | None:
    """Present only with INDEX_SOURCE=database."""
    sync: IndexSynchronizer | None = getattr(request.app.state, "sync", None)
    return sync


SyncDep = Annotated[IndexSynchronizer | None, Depends(get_synchronizer)]


def get_semantic(request: Request) -> tuple[SemanticIndex, Embedder] | None:
    """None when there are no vectors: semantic/hybrid modes are then unavailable."""
    sem: SemanticIndex | None = getattr(request.app.state, "semantic", None)
    embedder: Embedder | None = getattr(request.app.state, "embedder", None)
    return (sem, embedder) if sem is not None and embedder is not None else None


SemanticDep = Annotated[tuple[SemanticIndex, Embedder] | None, Depends(get_semantic)]


def get_session_factory(request: Request) -> SessionFactory:
    factory: SessionFactory | None = getattr(request.app.state, "db", None)
    if factory is None:
        raise HTTPException(status_code=503, detail="database is not configured")
    return factory


async def get_db(
    factory: Annotated[SessionFactory, Depends(get_session_factory)],
) -> AsyncIterator[AsyncSession]:
    """One session per request. Handlers commit explicitly, so a response is sent only after the data
    is stored; anything not committed is rolled back when the session closes."""
    async with factory() as session:
        yield session


DbSession = Annotated[AsyncSession, Depends(get_db)]
