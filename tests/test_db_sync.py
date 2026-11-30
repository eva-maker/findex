"""IndexSynchronizer: a worker's in-memory index follows the documents table."""

from collections.abc import AsyncIterator

import pytest

from findex.db.repository import DocumentEventRepository, DocumentRepository
from findex.db.session import SessionFactory, make_engine, make_session_factory, session_scope
from findex.db.sync import IndexSynchronizer
from findex.live import SearchSnapshot
from findex.web.service import run_search

pytestmark = pytest.mark.anyio


@pytest.fixture
async def factory(database_url: str) -> AsyncIterator[SessionFactory]:
    engine = make_engine(database_url)
    yield make_session_factory(engine)
    await engine.dispose()


async def add(factory: SessionFactory, title: str, content: str) -> int:
    async with session_scope(factory) as session:
        return (await DocumentRepository(session).create(title, content)).id


async def remove(factory: SessionFactory, doc_id: int) -> None:
    async with session_scope(factory) as session:
        assert await DocumentRepository(session).delete(doc_id)


def titles(snapshot: SearchSnapshot | None, query: str) -> list[str]:
    assert snapshot is not None
    return [h.title for h in run_search(snapshot.index, snapshot.store, query, 10, 1, "bm25").hits]


async def test_writes_are_recorded_as_events(factory: SessionFactory) -> None:
    doc_id = await add(factory, "A", "alpha")
    await remove(factory, doc_id)
    async with factory() as session:
        events = await DocumentEventRepository(session).since(0, 10)
    assert [(e.document_id, e.action) for e in events] == [(doc_id, "added"), (doc_id, "deleted")]


async def test_load_then_follow_changes(factory: SessionFactory) -> None:
    await add(factory, "Chess", "the machine played chess")
    published: list[SearchSnapshot] = []
    sync = IndexSynchronizer(factory, on_change=published.append)

    await sync.load()
    assert titles(sync.snapshot, "chess") == ["Chess"]

    gold = await add(factory, "Gold", "alchemists wanted gold")
    assert titles(sync.snapshot, "gold") == []  # not applied yet
    assert await sync.sync() == 1
    assert titles(sync.snapshot, "gold") == ["Gold"]

    await remove(factory, gold)
    assert await sync.sync() == 1
    assert titles(sync.snapshot, "gold") == []
    assert await sync.sync() == 0  # nothing new
    assert len(published) == 3  # load + two updates, every one a new snapshot


async def test_two_workers_converge(factory: SessionFactory) -> None:
    first, second = IndexSynchronizer(factory), IndexSynchronizer(factory)
    await first.load()
    await second.load()
    await add(factory, "Sea", "the old man and the sea")
    await first.sync()
    await second.sync()
    assert titles(first.snapshot, "sea") == titles(second.snapshot, "sea") == ["Sea"]


async def test_replaying_the_whole_log_is_harmless(factory: SessionFactory) -> None:
    keep = await add(factory, "Keep", "kept document")
    gone = await add(factory, "Gone", "deleted document")
    await remove(factory, gone)
    sync = IndexSynchronizer(factory)
    await sync.load()
    sync.last_event_id = 0  # pretend nothing was applied: every event is read again
    assert await sync.sync() == 3
    assert sync.snapshot is not None
    assert sync.snapshot.index.doc_ids() == {keep}


async def test_large_change_sets_are_applied_in_batches(factory: SessionFactory) -> None:
    sync = IndexSynchronizer(factory, batch_size=2)
    await sync.load()
    for i in range(5):
        await add(factory, f"doc {i}", f"text number {i}")
    assert await sync.sync() == 5
    assert sync.snapshot is not None and sync.snapshot.index.num_docs == 5


async def test_sync_before_load_is_an_error(factory: SessionFactory) -> None:
    with pytest.raises(RuntimeError):
        await IndexSynchronizer(factory).sync()
