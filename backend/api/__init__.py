"""API module for the Autonomous Agent Platform."""
from backend.api.auth import router as auth_router
from backend.api.agent import router as agent_router
from backend.api.agents import router as agents_router
from backend.api.documents import router as documents_router
from backend.api.workflows import router as workflows_router

__all__ = [
    "auth_router",
    "agent_router",
    "agents_router",
    "documents_router",
    "workflows_router",
]
