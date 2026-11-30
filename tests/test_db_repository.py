"""Repositories against a real database (SQLite by default, PostgreSQL with TEST_DATABASE_URL)."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from findex.db.models import SearchQuery
from findex.db.repository import (
    DocumentRepository,
    DuplicateDocumentError,
    SearchLogRepository,
    content_hash,
)
from findex.db.session import make_engine, make_session_factory

pytestmark = pytest.mark.anyio


@pytest.fixture
async def session(database_url: str) -> AsyncIterator[AsyncSession]:
    engine = make_engine(database_url)
    async with make_session_factory(engine)() as s:
        yield s
    await engine.dispose()


async def test_create_and_get_document(session: AsyncSession) -> None:
    repo = DocumentRepository(session)
    doc = await repo.create("Chess", "The old man played chess.")
    await session.commit()
    assert doc.id is not None
    assert doc.token_count == 5
    assert doc.content_hash == content_hash("The old man played chess.")
    loaded = await repo.get(doc.id)
    assert loaded is not None and loaded.title == "Chess"
    assert loaded.created_at is not None


async def test_duplicate_content_is_rejected(session: AsyncSession) -> None:
    repo = DocumentRepository(session)
    first = await repo.create("A", "same text")
    await session.commit()
    with pytest.raises(DuplicateDocumentError) as info:
        await repo.create("B", "same text")
    assert info.value.existing_id == first.id


async def test_list_is_paginated_and_ordered(session: AsyncSession) -> None:
    repo = DocumentRepository(session)
    for i in range(5):
        await repo.create(f"doc {i}", f"text number {i}")
    await session.commit()
    rows, total = await repo.list(limit=2, offset=2)
    assert total == 5
    assert [r.title for r in rows] == ["doc 2", "doc 3"]


async def test_delete(session: AsyncSession) -> None:
    repo = DocumentRepository(session)
    doc = await repo.create("A", "to be deleted")
    await session.commit()
    assert await repo.delete(doc.id) is True
    await session.commit()
    assert await repo.get(doc.id) is None
    assert await repo.delete(doc.id) is False


async def test_top_queries_aggregates_case_insensitively(session: AsyncSession) -> None:
    log = SearchLogRepository(session)
    for query, total, took in [
        ("chess", 3, 1.0),
        ("Chess", 3, 3.0),
        ("war", 0, 2.0),
        ("chess", 3, 2.0),
        ("war", 5, 4.0),
        ("gold", 1, 1.0),
    ]:
        await log.add(query, "keyword", "bm25", total, took)
    await session.commit()

    stats = await log.top_queries(limit=2, days=7)

    assert [(s.query, s.count) for s in stats] == [("chess", 3), ("war", 2)]
    assert stats[0].avg_took_ms == 2.0
    assert stats[0].zero_result_rate == 0.0
    assert stats[1].zero_result_rate == 0.5


async def test_top_queries_ignores_old_searches(session: AsyncSession) -> None:
    log = SearchLogRepository(session)
    await log.add("recent", "keyword", "bm25", 1, 1.0)
    await log.add("old", "keyword", "bm25", 1, 1.0)
    old = datetime.now(UTC) - timedelta(days=30)
    await session.execute(
        update(SearchQuery).where(SearchQuery.query == "old").values(created_at=old)
    )
    await session.commit()
    assert [s.query for s in await log.top_queries(limit=10, days=7)] == ["recent"]
