"""Unit tests for memory and RAG modules."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestShortTermMemory:
    def test_add_and_retrieve_messages(self):
        from backend.memory.memory import ShortTermMemory
        mem = ShortTermMemory(session_id="test-session")
        mem.add_message("user", "Hello")
        mem.add_message("assistant", "Hi there!")
        messages = mem.get_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"
        assert messages[1]["role"] == "assistant"

    def test_last_n_messages(self):
        from backend.memory.memory import ShortTermMemory
        mem = ShortTermMemory()
        for i in range(10):
            mem.add_message("user", f"Message {i}")
        last_3 = mem.get_messages(last_n=3)
        assert len(last_3) == 3
        assert last_3[-1]["content"] == "Message 9"

    def test_context_store_and_retrieve(self):
        from backend.memory.memory import ShortTermMemory
        mem = ShortTermMemory()
        mem.set_context("user_name", "Alice")
        mem.set_context("task_count", 5)
        assert mem.get_context("user_name") == "Alice"
        assert mem.get_context("task_count") == 5
        assert mem.get_context("missing_key", "default") == "default"

    def test_clear(self):
        from backend.memory.memory import ShortTermMemory
        mem = ShortTermMemory()
        mem.add_message("user", "Hello")
        mem.set_context("key", "value")
        mem.clear()
        assert mem.get_messages() == []
        assert mem.get_context("key") is None

    def test_to_langchain_messages(self):
        from backend.memory.memory import ShortTermMemory
        from langchain_core.messages import HumanMessage, AIMessage
        mem = ShortTermMemory()
        mem.add_message("user", "Hello")
        mem.add_message("assistant", "Hi!")
        lc_msgs = mem.to_langchain_messages()
        assert len(lc_msgs) == 2
        assert isinstance(lc_msgs[0], HumanMessage)
        assert isinstance(lc_msgs[1], AIMessage)

    def test_session_id_auto_generated(self):
        from backend.memory.memory import ShortTermMemory
        mem1 = ShortTermMemory()
        mem2 = ShortTermMemory()
        assert mem1.session_id != mem2.session_id


class TestLongTermMemoryNoPinecone:
    """Tests that run without Pinecone configured (graceful degradation)."""

    @pytest.mark.asyncio
    async def test_store_without_pinecone_returns_none(self):
        from backend.memory.memory import LongTermMemory
        mem = LongTermMemory(namespace="test")
        # No PINECONE_API_KEY set → should return None gracefully
        result = await mem.store("Some important fact")
        assert result is None  # graceful degradation

    @pytest.mark.asyncio
    async def test_retrieve_without_pinecone_returns_empty(self):
        from backend.memory.memory import LongTermMemory
        mem = LongTermMemory(namespace="test")
        results = await mem.retrieve("some query")
        assert results == []


class TestAgentMemory:
    @pytest.mark.asyncio
    async def test_conversation_flow(self):
        from backend.memory.memory import AgentMemory
        mem = AgentMemory(user_id="user-123", session_id="sess-456")
        mem.add_to_conversation("user", "What is Python?")
        mem.add_to_conversation("assistant", "Python is a programming language.")
        history = mem.get_conversation_history()
        assert len(history) == 2

    def test_format_memories_empty(self):
        from backend.memory.memory import AgentMemory
        mem = AgentMemory(user_id="u1")
        assert mem.format_memories_as_context([]) == ""

    def test_format_memories_with_data(self):
        from backend.memory.memory import AgentMemory
        mem = AgentMemory(user_id="u1")
        memories = [
            {"text": "User prefers Python", "score": 0.95},
            {"text": "Previous task about ML", "score": 0.88},
        ]
        context = mem.format_memories_as_context(memories)
        assert "[Relevant past context:]" in context
        assert "Python" in context
        assert "0.95" in context


class TestRAGPipelineNoPinecone:
    """Tests for RAG pipeline without Pinecone (graceful degradation)."""

    @pytest.mark.asyncio
    async def test_retrieve_without_pinecone_returns_empty(self):
        from backend.rag.pipeline import RAGPipeline
        pipeline = RAGPipeline()
        results = await pipeline.retrieve("test query", namespace="test_ns")
        assert results == []

    def test_chunk_text(self):
        from backend.rag.pipeline import chunk_text
        text = "This is a test document. " * 100
        metadata = {"document_id": "doc1", "user_id": "u1", "file_path": "/tmp/test.txt", "file_type": "txt"}
        chunks = chunk_text(text, metadata, chunk_size=200)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.page_content) <= 250  # with some tolerance

    def test_extract_text_unsupported_type(self):
        from backend.rag.pipeline import extract_text
        from backend.core.exceptions import DocumentProcessingError
        with pytest.raises(DocumentProcessingError):
            extract_text("/tmp/test.xyz", "xyz")
