from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SearchHit(BaseModel):
    doc_id: int
    title: str
    score: float
    snippet: str


class SearchResponse(BaseModel):
    query: str
    mode: str = "keyword"
    total: int = Field(description="Скільки документів підходить під запит (до пагінації).")
    page: int
    k: int = Field(description="Розмір сторінки.")
    took_ms: float
    results: list[SearchHit]


class DocumentResponse(BaseModel):
    doc_id: int
    title: str
    length: int = Field(description="Кількість токенів.")
    text: str


class TermCount(BaseModel):
    term: str
    count: int


class StatsResponse(BaseModel):
    doc_count: int
    token_count: int
    vocab_size: int
    avg_doc_length: float
    has_positions: bool
    top_terms: list[TermCount]
    uptime_s: float


class HealthResponse(BaseModel):
    status: str
    database: str = Field(
        default="disabled", description="`ok`, `unavailable`, or `disabled` when not configured."
    )


# --- /api/v1: documents and analytics (database-backed) ---


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255, examples=["The Chess Machine"])
    content: str = Field(min_length=1, max_length=5_000_000)


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    source: str
    token_count: int
    created_at: datetime


class DocumentDetail(DocumentOut):
    content: str


class DocumentPage(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int


class QueryStatsOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    query: str
    count: int
    avg_took_ms: float
    zero_result_rate: float = Field(description="Share of requests that found nothing, 0..1.")
