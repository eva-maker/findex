"""Async engine and session factory."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

type SessionFactory = async_sessionmaker[AsyncSession]


def normalize_url(url: str) -> str:
    """Accept the plain ``postgresql://`` URLs that hosting providers give and use the async driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url.removeprefix(prefix)
    return url


class _DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str | None = None


def database_url_from_env() -> str:
    """DATABASE_URL from the environment or a local .env file (used by Alembic and scripts)."""
    url = _DatabaseSettings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set (environment variable or .env)")
    return normalize_url(url)


def make_engine(url: str, echo: bool = False) -> AsyncEngine:
    # pool_pre_ping: transparently replace connections the server closed (restarts, idle timeouts).
    return create_async_engine(normalize_url(url), echo=echo, pool_pre_ping=True)


def make_session_factory(engine: AsyncEngine) -> SessionFactory:
    # expire_on_commit=False: objects stay readable after commit, needed to build API responses.
    return async_sessionmaker(engine, expire_on_commit=False)


@asynccontextmanager
async def session_scope(factory: SessionFactory) -> AsyncGenerator[AsyncSession]:
    """Unit of work: commit on success, roll back on any exception."""
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except BaseException:
            await session.rollback()
            raise
