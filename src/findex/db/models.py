"""ORM models.

Types are kept portable (no PostgreSQL-only column types), so the same models run on PostgreSQL in
production and on SQLite in fast unit tests. Migrations live in ``migrations/`` (Alembic).
"""

from datetime import datetime

from sqlalchemy import DateTime, Float, Index, Integer, MetaData, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Deterministic constraint names, so Alembic autogenerate produces stable migrations.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Document(Base):
    """A text document stored in the database (uploaded through the API or imported from a corpus)."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(255))
    source: Mapped[str] = mapped_column(String(32), default="api")
    content: Mapped[str] = mapped_column(Text)
    # SHA-256 of the content: the same text is stored only once.
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    token_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    def __repr__(self) -> str:
        return f"Document(id={self.id}, title={self.title!r})"


class SearchQuery(Base):
    """One executed search request, used for analytics (popular queries, latency, zero-result rate)."""

    __tablename__ = "search_queries"
    __table_args__ = (Index("ix_search_queries_created_at", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    query: Mapped[str] = mapped_column(String(200))
    mode: Mapped[str] = mapped_column(String(16))
    scorer: Mapped[str] = mapped_column(String(16))
    total: Mapped[int] = mapped_column(Integer)
    took_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DocumentEvent(Base):
    """Change log of the documents table, written in the same transaction as the change.

    Every service worker keeps its own in-memory search index and catches up by reading events after
    the last one it applied. No foreign key: the event must outlive a deleted document.
    """

    __tablename__ = "document_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(16))  # "added" | "deleted"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
