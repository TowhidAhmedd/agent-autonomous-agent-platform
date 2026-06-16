"""
Autonomous Agent Platform — FastAPI Application Entry Point.

Registers all routers, middleware, startup/shutdown hooks,
rate limiting, CORS, and global exception handlers.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.api.auth import router as auth_router
from backend.api.agent import router as agent_router
from backend.api.agents import router as agents_router
from backend.api.documents import router as documents_router
from backend.api.workflows import router as workflows_router
from backend.core.config import settings
from backend.core.exceptions import AgentPlatformError
from backend.core.logging import get_logger, setup_logging
from backend.database.session import create_tables, check_db_connection

# Configure logging before anything else
setup_logging()
logger = get_logger(__name__)

# Rate limiter
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    logger.info("app_starting", version=settings.APP_VERSION)

    # Create upload directory
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

    # Initialize database tables
    try:
        await create_tables()
        db_ok = await check_db_connection()
        logger.info("database_ready", connected=db_ok)
    except Exception as e:
        logger.error("database_startup_failed", error=str(e))

    # Configure LangSmith tracing if enabled
    if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
        os.environ["LANGCHAIN_ENDPOINT"] = settings.LANGCHAIN_ENDPOINT
        logger.info("langsmith_tracing_enabled", project=settings.LANGCHAIN_PROJECT)

    yield  # Application runs here

    logger.info("app_shutting_down")


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Production-grade Autonomous Agent Platform with multi-agent orchestration, "
        "RAG pipeline, long-term memory, tool execution, and LangSmith observability."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware ─────────────────────────────────────────────────────────────────

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global exception handlers ─────────────────────────────────────────────────

@app.exception_handler(AgentPlatformError)
async def platform_error_handler(request: Request, exc: AgentPlatformError):
    """Convert platform-specific exceptions to HTTP responses."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": exc.message, "type": exc.__class__.__name__},
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    """Catch-all for unhandled exceptions."""
    logger.error("unhandled_exception", path=str(request.url), error=str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred"},
    )


# ── Routers ────────────────────────────────────────────────────────────────────

app.include_router(auth_router)
app.include_router(agent_router)
app.include_router(agents_router)
app.include_router(documents_router)
app.include_router(workflows_router)

# ── Health endpoints ───────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
async def health_check():
    """Quick health check for load balancers and monitoring."""
    db_ok = await check_db_connection()
    return {
        "status": "healthy" if db_ok else "degraded",
        "version": settings.APP_VERSION,
        "database": db_ok,
        "services": {
            "llm": "openai" if settings.OPENAI_API_KEY else "groq" if settings.GROQ_API_KEY else "none",
            "vector_store": "pinecone" if settings.PINECONE_API_KEY else "none",
            "tracing": "langsmith" if settings.LANGCHAIN_TRACING_V2 else "none",
        },
    }


@app.get("/", tags=["Root"])
async def root():
    """API root — links to documentation."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
    }
