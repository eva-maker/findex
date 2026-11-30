"""Data access: all SQL lives here, so the API layer works with plain Python objects."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import case, delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from findex.db.models import Document, SearchQuery
from findex.tokens import tokenize


class DuplicateDocumentError(Exception):
    """A document with exactly the same content already exists."""

    def __init__(self, existing_id: int) -> None:
        super().__init__(f"document with the same content already exists (id={existing_id})")
        self.existing_id = existing_id


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, title: str, content: str, source: str = "api") -> Document:
        digest = content_hash(content)
        existing = await self.session.scalar(
            select(Document.id).where(Document.content_hash == digest)
        )
        if existing is not None:
            raise DuplicateDocumentError(existing)
        doc = Document(
            title=title,
            source=source,
            content=content,
            content_hash=digest,
            token_count=sum(1 for _ in tokenize(content)),
        )
        self.session.add(doc)
        try:
            # flush, not commit: the caller owns the transaction; flush assigns the id.
            await self.session.flush()
        except IntegrityError as error:
            # Lost a race with a concurrent insert of the same content.
            await self.session.rollback()
            existing = await self.session.scalar(
                select(Document.id).where(Document.content_hash == digest)
            )
            raise DuplicateDocumentError(existing or 0) from error
        return doc

    async def get(self, doc_id: int) -> Document | None:
        return await self.session.get(Document, doc_id)

    async def list(self, limit: int, offset: int) -> tuple[Sequence[Document], int]:
        total = await self.session.scalar(select(func.count()).select_from(Document)) or 0
        rows = await self.session.scalars(
            select(Document).order_by(Document.id).limit(limit).offset(offset)
        )
        return rows.all(), total

    async def delete(self, doc_id: int) -> bool:
        result = await self.session.execute(delete(Document).where(Document.id == doc_id))
        return bool(getattr(result, "rowcount", 0))


@dataclass(frozen=True, slots=True)
class QueryStats:
    query: str
    count: int
    avg_took_ms: float
    zero_result_rate: float


class SearchLogRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add(self, query: str, mode: str, scorer: str, total: int, took_ms: float) -> None:
        self.session.add(
            SearchQuery(query=query, mode=mode, scorer=scorer, total=total, took_ms=took_ms)
        )
        await self.session.flush()

    async def top_queries(
        self, limit: int, days: int, now: datetime | None = None
    ) -> list[QueryStats]:
        """Most frequent queries in the last ``days`` days (case-insensitive)."""
        since = (now or datetime.now(UTC)) - timedelta(days=days)
        normalized = func.lower(SearchQuery.query)
        count = func.count()
        stmt = (
            select(
                normalized.label("query"),
                count.label("hits"),
                func.avg(SearchQuery.took_ms).label("avg_took_ms"),
                func.avg(case((SearchQuery.total == 0, 1.0), else_=0.0)).label("zero_rate"),
            )
            .where(SearchQuery.created_at >= since)
            .group_by(normalized)
            .order_by(count.desc(), normalized)
            .limit(limit)
        )
        rows = await self.session.execute(stmt)
        return [
            QueryStats(
                query=row.query,
                count=row.hits,
                avg_took_ms=round(float(row.avg_took_ms), 2),
                zero_result_rate=round(float(row.zero_rate), 3),
            )
            for row in rows
        ]
