"""
Memory system for the Autonomous Agent Platform.

Short-term: In-memory conversation state (dict-based).
Long-term:  Pinecone vector store for semantic retrieval.
"""
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.core.config import settings
from backend.core.exceptions import MemoryError
from backend.core.logging import get_logger

logger = get_logger(__name__)


class ShortTermMemory:
    """
    Conversation-scoped in-memory store.
    Holds message history and scratchpad for a single session.
    """

    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or str(uuid.uuid4())
        self._messages: List[Dict[str, Any]] = []
        self._context: Dict[str, Any] = {}
        self._created_at = datetime.now(timezone.utc)

    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Append a message to short-term memory."""
        self._messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        })

    def get_messages(self, last_n: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve messages, optionally limiting to the last N."""
        if last_n:
            return self._messages[-last_n:]
        return list(self._messages)

    def set_context(self, key: str, value: Any) -> None:
        """Store a key-value pair in the session context."""
        self._context[key] = value

    def get_context(self, key: str, default: Any = None) -> Any:
        """Retrieve a context value."""
        return self._context.get(key, default)

    def clear(self) -> None:
        """Clear all messages and context."""
        self._messages.clear()
        self._context.clear()

    def to_langchain_messages(self):
        """Convert stored messages to LangChain message objects."""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        lc_messages = []
        for msg in self._messages:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            elif role == "system":
                lc_messages.append(SystemMessage(content=content))
        return lc_messages

    def __repr__(self) -> str:
        return f"<ShortTermMemory(session={self.session_id}, messages={len(self._messages)})>"


class LongTermMemory:
    """
    Pinecone-backed vector memory for semantic search across sessions.
    Falls back gracefully when Pinecone is not configured.
    """

    def __init__(self, namespace: str = "default"):
        self.namespace = namespace
        self._index = None
        self._embeddings = None
        self._initialized = False

    def _init(self) -> bool:
        """Lazy initialization of Pinecone connection."""
        if self._initialized:
            return self._index is not None

        if not settings.PINECONE_API_KEY:
            logger.warning("pinecone_not_configured", reason="PINECONE_API_KEY missing")
            self._initialized = True
            return False

        try:
            from pinecone import Pinecone, ServerlessSpec
            from backend.core.llm import get_embedding_model

            pc = Pinecone(api_key=settings.PINECONE_API_KEY)

            # Create index if it doesn't exist
            existing = [i.name for i in pc.list_indexes()]
            if settings.PINECONE_INDEX_NAME not in existing:
                pc.create_index(
                    name=settings.PINECONE_INDEX_NAME,
                    dimension=1536,  # text-embedding-3-small
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )
                logger.info("pinecone_index_created", index=settings.PINECONE_INDEX_NAME)

            self._index = pc.Index(settings.PINECONE_INDEX_NAME)
            self._embeddings = get_embedding_model()
            self._initialized = True
            logger.info("pinecone_connected", index=settings.PINECONE_INDEX_NAME)
            return True

        except Exception as e:
            logger.error("pinecone_init_failed", error=str(e))
            self._initialized = True
            return False

    async def store(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        memory_id: Optional[str] = None,
    ) -> Optional[str]:
        """
        Embed and store text in long-term memory.

        Args:
            text: Content to memorize
            metadata: Additional metadata to store alongside the vector
            memory_id: Optional custom ID (auto-generated if None)

        Returns:
            ID of the stored memory, or None if storage failed
        """
        if not self._init():
            logger.debug("long_term_memory_skipped", reason="not_configured")
            return None

        try:
            mem_id = memory_id or str(uuid.uuid4())
            embedding = self._embeddings.embed_query(text)

            meta = {
                "text": text[:1000],  # Pinecone metadata limit
                "stored_at": datetime.now(timezone.utc).isoformat(),
                "namespace": self.namespace,
            }
            if metadata:
                meta.update(metadata)

            self._index.upsert(
                vectors=[{"id": mem_id, "values": embedding, "metadata": meta}],
                namespace=self.namespace,
            )
            logger.debug("memory_stored", id=mem_id, text_len=len(text))
            return mem_id

        except Exception as e:
            logger.error("memory_store_failed", error=str(e))
            return None

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Semantically retrieve relevant memories.

        Args:
            query: Query text to search for
            top_k: Maximum number of results
            score_threshold: Minimum similarity score (0-1)

        Returns:
            List of matching memories with text, score, and metadata
        """
        if not self._init():
            return []

        try:
            query_embedding = self._embeddings.embed_query(query)
            results = self._index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                namespace=self.namespace,
            )

            memories = []
            for match in results.matches:
                if match.score >= score_threshold:
                    memories.append({
                        "id": match.id,
                        "text": match.metadata.get("text", ""),
                        "score": match.score,
                        "metadata": match.metadata,
                    })

            logger.debug("memory_retrieved", query_len=len(query), results=len(memories))
            return memories

        except Exception as e:
            logger.error("memory_retrieve_failed", error=str(e))
            return []

    async def delete(self, memory_id: str) -> bool:
        """Delete a specific memory by ID."""
        if not self._init():
            return False
        try:
            self._index.delete(ids=[memory_id], namespace=self.namespace)
            return True
        except Exception as e:
            logger.error("memory_delete_failed", id=memory_id, error=str(e))
            return False


class AgentMemory:
    """
    Combined memory interface for agents.
    Wraps both short-term and long-term memory.
    """

    def __init__(self, user_id: str, session_id: Optional[str] = None):
        self.user_id = user_id
        self.short_term = ShortTermMemory(session_id=session_id)
        self.long_term = LongTermMemory(namespace=f"user_{user_id}")

    async def remember(self, text: str, metadata: Optional[Dict] = None) -> Optional[str]:
        """Store something in long-term memory."""
        return await self.long_term.store(text, metadata=metadata)

    async def recall(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve relevant long-term memories."""
        return await self.long_term.retrieve(query, top_k=top_k)

    def add_to_conversation(self, role: str, content: str) -> None:
        """Add a message to short-term conversation memory."""
        self.short_term.add_message(role, content)

    def get_conversation_history(self, last_n: int = 10) -> List[Dict]:
        """Get recent conversation history."""
        return self.short_term.get_messages(last_n=last_n)

    def format_memories_as_context(self, memories: List[Dict]) -> str:
        """Format retrieved memories as a string context block."""
        if not memories:
            return ""
        parts = ["[Relevant past context:]"]
        for i, mem in enumerate(memories, 1):
            score = mem.get("score", 0)
            text = mem.get("text", "")
            parts.append(f"{i}. (relevance: {score:.2f}) {text}")
        return "\n".join(parts)
