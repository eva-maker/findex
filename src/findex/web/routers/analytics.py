from typing import Annotated

from fastapi import APIRouter, Query

from findex.db.repository import SearchLogRepository
from findex.web.deps import DbSession
from findex.web.schemas import QueryStatsOut

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


@router.get("/top-queries", response_model=list[QueryStatsOut])
async def top_queries(
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
    days: Annotated[int, Query(ge=1, le=365)] = 7,
) -> list[QueryStatsOut]:
    """Most frequent search queries over the last `days` days, with latency and zero-result rate."""
    stats = await SearchLogRepository(session).top_queries(limit=limit, days=days)
    return [QueryStatsOut.model_validate(s) for s in stats]
