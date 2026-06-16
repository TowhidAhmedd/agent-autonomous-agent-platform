"""
Shared pytest fixtures for the Autonomous Agent Platform test suite.
Uses SQLite in-memory for all DB operations — no PostgreSQL required.
"""
import asyncio
import os
import sys

import pytest
import pytest_asyncio

# ── Must set env vars BEFORE any backend import ───────────────────────────────
os.environ["SECRET_KEY"] = "test-secret-key-for-testing-only-32chars!!"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["SYNC_DATABASE_URL"] = "sqlite:///:memory:"
os.environ["OPENAI_API_KEY"] = "sk-test-fake-key-for-testing-only"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_API_KEY"] = ""
os.environ["UPLOAD_DIR"] = "/tmp/test_uploads"
os.environ["PINECONE_API_KEY"] = ""
os.environ["GROQ_API_KEY"] = ""
os.environ["LOG_LEVEL"] = "WARNING"   # suppress noise during tests
os.environ["LOG_FORMAT"] = "console"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.makedirs("/tmp/test_uploads", exist_ok=True)


# ── Shared async fixtures ─────────────────────────────────────────────────────

@pytest_asyncio.fixture(scope="session")
async def initialized_db():
    """Create all tables in the in-memory SQLite DB once per session."""
    from backend.database.session import engine
    from backend.database.models import Base
    # SQLite pool_size kwargs not supported — use NullPool
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
    from sqlalchemy.pool import StaticPool

    test_engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield test_engine
    await test_engine.dispose()


@pytest.fixture(scope="session")
def app(initialized_db):
    """
    FastAPI test app backed by a real in-memory SQLite DB.
    Patches the session engine so all requests use the test DB.
    """
    from sqlalchemy.ext.asyncio import async_sessionmaker, AsyncSession
    from sqlalchemy.pool import StaticPool
    from sqlalchemy.ext.asyncio import create_async_engine

    test_engine = initialized_db

    TestSessionLocal = async_sessionmaker(
        test_engine, class_=AsyncSession,
        expire_on_commit=False, autoflush=False,
    )

    async def override_get_db():
        async with TestSessionLocal() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    # Import app AFTER env vars are set
    from backend.main import app as fastapi_app
    from backend.database.session import get_db
    fastapi_app.dependency_overrides[get_db] = override_get_db

    yield fastapi_app

    fastapi_app.dependency_overrides.clear()


@pytest.fixture(scope="session")
def client(app):
    """Synchronous TestClient wrapping the test app."""
    from fastapi.testclient import TestClient
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ── Convenience fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_user_data():
    return {
        "username": "testuser",
        "email": "test@example.com",
        "password": "SecurePass123!",
    }

@pytest.fixture
def sample_goal():
    return "Calculate the sum of 2 + 2 and explain the result."
