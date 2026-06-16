"""
Document management API endpoints.
Handles file upload, RAG indexing, and knowledge base querying.
"""
import os
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.schemas import DocumentResponse, RAGQueryRequest, RAGQueryResponse
from backend.core.config import settings
from backend.core.security import get_current_user, TokenData
from backend.core.logging import get_logger
from backend.core.exceptions import DocumentProcessingError, RAGError
from backend.database.session import get_db
from backend.database.repositories import DocumentRepository
from backend.rag.pipeline import rag_pipeline

logger = get_logger(__name__)
router = APIRouter(prefix="/api/documents", tags=["Documents"])

SUPPORTED_TYPES = {
    "application/pdf": "pdf",
    "text/plain": "txt",
    "text/markdown": "md",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
}
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload and index a document into the knowledge base.

    Supported: PDF, TXT, Markdown, DOCX
    Max size: configured via MAX_UPLOAD_SIZE_MB
    """
    # Validate extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{suffix}'. Allowed: {SUPPORTED_EXTENSIONS}",
        )

    file_type = suffix.lstrip(".")

    # Read & size-check
    content = await file.read()
    if len(content) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.MAX_UPLOAD_SIZE_MB}MB limit",
        )

    # Save to uploads directory
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document_id = str(uuid.uuid4())
    safe_filename = f"{document_id}{suffix}"
    file_path = upload_dir / safe_filename

    file_path.write_bytes(content)
    logger.info("file_saved", document_id=document_id, size=len(content))

    try:
        # Ingest into RAG pipeline
        chunk_count, content_preview = await rag_pipeline.ingest(
            file_path=str(file_path),
            file_type=file_type,
            document_id=document_id,
            user_id=current_user.user_id,
        )

        # Store in DB
        repo = DocumentRepository(db)
        document = await repo.create(
            id=document_id,
            user_id=current_user.user_id,
            filename=safe_filename,
            original_filename=file.filename or safe_filename,
            file_type=file_type,
            file_size=len(content),
            content_preview=content_preview[:500] if content_preview else None,
            chunk_count=chunk_count,
            pinecone_namespace=f"user_{current_user.user_id}",
            is_indexed=True,
        )

        logger.info(
            "document_uploaded",
            document_id=document_id,
            chunks=chunk_count,
            user=current_user.user_id,
        )
        return document

    except DocumentProcessingError as e:
        # Clean up failed upload
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e.message),
        )
    except Exception as e:
        if file_path.exists():
            file_path.unlink()
        logger.error("document_upload_failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document processing failed",
        )


@router.get("", response_model=List[DocumentResponse])
async def list_documents(
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List all documents in the current user's knowledge base."""
    repo = DocumentRepository(db)
    documents = await repo.get_user_documents(current_user.user_id)
    return documents


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get details of a specific document."""
    repo = DocumentRepository(db)
    doc = await repo.get_by_id(document_id)

    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if doc.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    return doc


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    current_user: TokenData = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a document and remove it from the vector store."""
    repo = DocumentRepository(db)
    doc = await repo.get_by_id(document_id)

    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    if doc.user_id != current_user.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    # Remove from vector store
    namespace = f"user_{current_user.user_id}"
    await rag_pipeline.delete_document(document_id, namespace)

    # Remove file
    file_path = Path(settings.UPLOAD_DIR) / doc.filename
    if file_path.exists():
        file_path.unlink()

    await repo.delete(document_id)
    logger.info("document_deleted", document_id=document_id)


@router.post("/query", response_model=RAGQueryResponse)
async def query_knowledge_base(
    request: RAGQueryRequest,
    current_user: TokenData = Depends(get_current_user),
):
    """
    Query the knowledge base with a natural language question.
    Returns the most relevant document chunks.
    """
    namespace = f"user_{current_user.user_id}"
    results = await rag_pipeline.retrieve(
        query=request.query,
        namespace=namespace,
        top_k=request.top_k,
        document_id=request.document_id,
    )

    return RAGQueryResponse(
        query=request.query,
        results=results,
        total_results=len(results),
    )
