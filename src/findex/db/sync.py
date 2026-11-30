"""Keeps a worker's in-memory search index in sync with the documents table."""

import asyncio
import logging
import time
from collections.abc import Callable

from findex.db.repository import DocumentEventRepository, DocumentRepository
from findex.db.session import SessionFactory
from findex.live import SearchSnapshot, apply_changes, build_snapshot

log = logging.getLogger(__name__)


class IndexSynchronizer:
    """Loads all documents once, then applies the change log (``document_events``) incrementally.

    Updates build a new immutable snapshot off the event loop and publish it with one assignment.
    Applying events is idempotent (touched documents are removed and re-added from their current
    state in the database), so reading an event twice, or a change racing with the initial load,
    is harmless.
    """

    def __init__(
        self,
        factory: SessionFactory,
        on_change: Callable[[SearchSnapshot], None] | None = None,
        positions: bool = True,
        batch_size: int = 500,
    ) -> None:
        self.factory = factory
        self.on_change = on_change
        self.positions = positions
        self.batch_size = batch_size
        self.snapshot: SearchSnapshot | None = None
        self.last_event_id = 0
        # One update at a time per worker: a request-triggered sync and the poller never overlap.
        self._lock = asyncio.Lock()

    def _publish(self, snapshot: SearchSnapshot, last_event_id: int) -> None:
        self.snapshot = snapshot
        self.last_event_id = last_event_id
        if self.on_change is not None:
            self.on_change(snapshot)

    async def load(self) -> SearchSnapshot:
        async with self._lock:
            started = time.perf_counter()
            async with self.factory() as session:
                # Event id first, documents second: anything committed in between is in the documents
                # AND replayed later, which is harmless because applying is idempotent.
                last = await DocumentEventRepository(session).last_id()
                docs = await DocumentRepository(session).source_docs()
            snapshot = await asyncio.to_thread(build_snapshot, docs, self.positions)
            self._publish(snapshot, last)
            log.info(
                "search index loaded from the database: %d documents, %d terms in %.2f s",
                snapshot.index.num_docs,
                len(snapshot.index),
                time.perf_counter() - started,
            )
            return snapshot

    async def sync(self) -> int:
        """Apply all new events. Returns how many were applied."""
        if self.snapshot is None:
            raise RuntimeError("load() must be called first")
        applied = 0
        async with self._lock:
            while True:
                async with self.factory() as session:
                    events = await DocumentEventRepository(session).since(
                        self.last_event_id, self.batch_size
                    )
                    if not events:
                        break
                    touched = {e.document_id for e in events}
                    current = await DocumentRepository(session).source_docs(touched)
                snapshot = await asyncio.to_thread(
                    apply_changes, self.snapshot, touched, current, self.positions
                )
                self._publish(snapshot, events[-1].id)
                applied += len(events)
                if len(events) < self.batch_size:
                    break
        if applied:
            log.info("search index updated: %d events, last id %d", applied, self.last_event_id)
        return applied

    async def run(self, interval: float) -> None:
        """Background loop: pick up changes made by other workers or processes."""
        while True:
            await asyncio.sleep(interval)
            try:
                await self.sync()
            except Exception:
                log.warning("search index sync failed; will retry", exc_info=True)
