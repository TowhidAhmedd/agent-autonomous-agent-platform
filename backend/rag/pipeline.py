"""
RAG (Retrieval-Augmented Generation) pipeline.

Handles document ingestion, chunking, embedding, and retrieval
using LangChain and Pinecone as the vector store.
"""
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.core.config import settings
from backend.core.exceptions import DocumentProcessingError, RAGError
from backend.core.logging import get_logger

logger = get_logger(__name__)

# Chunking defaults
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file using pypdf."""
    try:
        import pypdf
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            return "\n\n".join(
                page.extract_text() or "" for page in reader.pages
            ).strip()
    except Exception as e:
        raise DocumentProcessingError(file_path, f"PDF extraction failed: {e}")


def extract_text_from_txt(file_path: str) -> str:
    """Read a plain text file."""
    try:
        return Path(file_path).read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        raise DocumentProcessingError(file_path, f"Text read failed: {e}")


def extract_text_from_markdown(file_path: str) -> str:
    """Read a markdown file as plain text."""
    return extract_text_from_txt(file_path)


def extract_text_from_docx(file_path: str) -> str:
    """Extract text from a .docx Word document."""
    try:
        import docx
        doc = docx.Document(file_path)
        return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    except Exception as e:
        raise DocumentProcessingError(file_path, f"DOCX extraction failed: {e}")


def extract_text(file_path: str, file_type: str) -> str:
    """
    Dispatch to the appropriate extractor based on file type.

    Args:
        file_path: Absolute path to the file
        file_type: MIME type or extension ('pdf', 'txt', 'md', 'docx')

    Returns:
        Extracted plain text content

    Raises:
        DocumentProcessingError: If extraction fails or type is unsupported
    """
    ext = file_type.lower().lstrip(".")
    extractors = {
        "pdf": extract_text_from_pdf,
        "txt": extract_text_from_txt,
        "text/plain": extract_text_from_txt,
        "md": extract_text_from_markdown,
        "markdown": extract_text_from_markdown,
        "docx": extract_text_from_docx,
        "application/pdf": extract_text_from_pdf,
    }
    extractor = extractors.get(ext)
    if not extractor:
        raise DocumentProcessingError(
            file_path, f"Unsupported file type: '{file_type}'"
        )
    return extractor(file_path)


def chunk_text(
    text: str,
    metadata: Dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[LCDocument]:
    """
    Split text into overlapping chunks for embedding.

    Args:
        text: Full document text
        metadata: Metadata to attach to each chunk
        chunk_size: Target characters per chunk
        chunk_overlap: Overlap between adjacent chunks

    Returns:
        List of LangChain Document chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.create_documents([text], metadatas=[metadata])
    logger.info("text_chunked", total_chunks=len(chunks), chunk_size=chunk_size)
    return chunks


class RAGPipeline:
    """
    Production RAG pipeline for document upload, indexing, and retrieval.

    Usage:
        pipeline = RAGPipeline()
        chunk_count = await pipeline.ingest(file_path, file_type, document_id, user_id)
        results = await pipeline.retrieve("search query", namespace="user_123")
    """

    def __init__(self):
        self._vector_store = None
        self._embeddings = None
        self._initialized = False

    def _init(self) -> bool:
        """Lazy initialization of Pinecone vector store."""
        if self._initialized:
            return self._vector_store is not None

        if not settings.PINECONE_API_KEY:
            logger.warning("rag_pipeline_no_pinecone", reason="PINECONE_API_KEY missing")
            self._initialized = True
            return False

        try:
            from pinecone import Pinecone, ServerlessSpec
            from backend.core.llm import get_embedding_model

            pc = Pinecone(api_key=settings.PINECONE_API_KEY)

            existing = [i.name for i in pc.list_indexes()]
            if settings.PINECONE_INDEX_NAME not in existing:
                pc.create_index(
                    name=settings.PINECONE_INDEX_NAME,
                    dimension=1536,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )

            self._pinecone_index = pc.Index(settings.PINECONE_INDEX_NAME)
            self._embeddings = get_embedding_model()
            self._initialized = True
            logger.info("rag_pipeline_ready")
            return True

        except Exception as e:
            logger.error("rag_pipeline_init_failed", error=str(e))
            self._initialized = True
            return False

    async def ingest(
        self,
        file_path: str,
        file_type: str,
        document_id: str,
        user_id: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Tuple[int, str]:
        """
        Full ingestion pipeline: extract → chunk → embed → store.

        Args:
            file_path: Path to the uploaded file
            file_type: File extension/MIME type
            document_id: Unique document identifier
            user_id: Owning user's ID (used as namespace)
            chunk_size: Characters per chunk

        Returns:
            Tuple of (chunk_count, content_preview)

        Raises:
            RAGError: If ingestion fails
        """
        try:
            # 1. Extract text
            text = extract_text(file_path, file_type)
            if not text.strip():
                raise RAGError(f"No text extracted from document {document_id}")

            content_preview = text[:500].replace("\n", " ").strip()

            # 2. Chunk
            metadata = {
                "document_id": document_id,
                "user_id": user_id,
                "file_path": file_path,
                "file_type": file_type,
            }
            chunks = chunk_text(text, metadata, chunk_size=chunk_size)

            if not self._init():
                logger.warning("rag_ingest_no_vectorstore", document_id=document_id)
                return len(chunks), content_preview

            # 3. Embed and store
            namespace = f"user_{user_id}"
            vectors = []
            for i, chunk in enumerate(chunks):
                embedding = self._embeddings.embed_query(chunk.page_content)
                chunk_id = f"{document_id}_chunk_{i}"
                vectors.append({
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": {
                        **chunk.metadata,
                        "text": chunk.page_content[:500],
                        "chunk_index": i,
                    },
                })

            # Upsert in batches of 100
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self._pinecone_index.upsert(vectors=batch, namespace=namespace)

            logger.info(
                "document_ingested",
                document_id=document_id,
                chunks=len(chunks),
                namespace=namespace,
            )
            return len(chunks), content_preview

        except DocumentProcessingError:
            raise
        except Exception as e:
            raise RAGError(f"Ingestion failed for {document_id}: {e}") from e

    async def retrieve(
        self,
        query: str,
        namespace: str,
        top_k: int = 5,
        score_threshold: float = 0.5,
        document_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic retrieval of document chunks.

        Args:
            query: Search query
            namespace: Pinecone namespace (typically 'user_{id}')
            top_k: Max results
            score_threshold: Minimum similarity score
            document_id: Optional filter to a specific document

        Returns:
            List of matching chunks with text and metadata
        """
        if not self._init():
            logger.warning("rag_retrieve_no_vectorstore")
            return []

        try:
            query_embedding = self._embeddings.embed_query(query)
            filter_dict = {}
            if document_id:
                filter_dict["document_id"] = {"$eq": document_id}

            results = self._pinecone_index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                namespace=namespace,
                filter=filter_dict if filter_dict else None,
            )

            chunks = []
            for match in results.matches:
                if match.score >= score_threshold:
                    chunks.append({
                        "id": match.id,
                        "text": match.metadata.get("text", ""),
                        "score": round(match.score, 4),
                        "document_id": match.metadata.get("document_id", ""),
                        "chunk_index": match.metadata.get("chunk_index", 0),
                    })

            logger.info("rag_retrieved", query_len=len(query), results=len(chunks))
            return chunks

        except Exception as e:
            logger.error("rag_retrieve_failed", error=str(e))
            return []

    async def delete_document(self, document_id: str, namespace: str) -> bool:
        """Delete all chunks for a document from the vector store."""
        if not self._init():
            return False
        try:
            # Fetch all chunk IDs for this document
            # Pinecone requires deleting by known IDs or filter
            self._pinecone_index.delete(
                filter={"document_id": {"$eq": document_id}},
                namespace=namespace,
            )
            logger.info("document_deleted_from_vectorstore", document_id=document_id)
            return True
        except Exception as e:
            logger.error("rag_delete_failed", document_id=document_id, error=str(e))
            return False


# Module-level singleton
rag_pipeline = RAGPipeline()
