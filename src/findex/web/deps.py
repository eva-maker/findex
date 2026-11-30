from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from findex.db.session import SessionFactory
from findex.models import Index
from findex.semantic import Embedder, SemanticIndex
from findex.web.settings import Settings


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_index(request: Request) -> Index:
    index: Index | None = getattr(request.app.state, "index", None)
    if index is None:
        # Індекс ще не завантажено (або lifespan не запускався): чесно кажемо «зараз недоступно».
        raise HTTPException(status_code=503, detail="індекс ще не завантажено")
    return index


IndexDep = Annotated[Index, Depends(get_index)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_semantic(request: Request) -> tuple[SemanticIndex, Embedder] | None:
    """None — векторів немає: режими semantic/hybrid тоді недоступні."""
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
