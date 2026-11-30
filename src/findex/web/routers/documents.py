from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status

from findex.db.repository import DocumentRepository, DuplicateDocumentError
from findex.web.deps import DbSession
from findex.web.schemas import DocumentCreate, DocumentDetail, DocumentOut, DocumentPage

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentOut,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"description": "A document with the same content already exists"}},
)
async def create_document(payload: DocumentCreate, session: DbSession) -> DocumentOut:
    repo = DocumentRepository(session)
    try:
        doc = await repo.create(payload.title, payload.content)
    except DuplicateDocumentError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(error)) from error
    await session.commit()
    return DocumentOut.model_validate(doc)


@router.get("", response_model=DocumentPage)
async def list_documents(
    session: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentPage:
    rows, total = await DocumentRepository(session).list(limit, offset)
    return DocumentPage(
        items=[DocumentOut.model_validate(r) for r in rows], total=total, limit=limit, offset=offset
    )


@router.get("/{doc_id}", response_model=DocumentDetail, responses={404: {}})
async def get_document(doc_id: int, session: DbSession) -> DocumentDetail:
    doc = await DocumentRepository(session).get(doc_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"document {doc_id} not found")
    return DocumentDetail.model_validate(doc)


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, responses={404: {}})
async def delete_document(doc_id: int, session: DbSession) -> Response:
    if not await DocumentRepository(session).delete(doc_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"document {doc_id} not found")
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
