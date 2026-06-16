"""
Custom exceptions for the Autonomous Agent Platform.
Provides typed error handling across all layers.
"""
from typing import Any, Optional


class AgentPlatformError(Exception):
    """Base exception for all platform errors."""

    def __init__(self, message: str, details: Optional[Any] = None):
        self.message = message
        self.details = details
        super().__init__(message)


class AuthenticationError(AgentPlatformError):
    """Raised when authentication fails."""
    pass


class AuthorizationError(AgentPlatformError):
    """Raised when a user lacks required permissions."""
    pass


class AgentExecutionError(AgentPlatformError):
    """Raised when an agent fails during execution."""
    pass


class ToolExecutionError(AgentPlatformError):
    """Raised when a tool fails during execution."""

    def __init__(self, tool_name: str, message: str, details: Optional[Any] = None):
        self.tool_name = tool_name
        super().__init__(f"Tool '{tool_name}' failed: {message}", details)


class MemoryError(AgentPlatformError):
    """Raised when memory operations fail."""
    pass


class RAGError(AgentPlatformError):
    """Raised when RAG pipeline operations fail."""
    pass


class DocumentProcessingError(AgentPlatformError):
    """Raised when document ingestion fails."""

    def __init__(self, filename: str, message: str, details: Optional[Any] = None):
        self.filename = filename
        super().__init__(f"Failed to process '{filename}': {message}", details)


class LLMError(AgentPlatformError):
    """Raised when LLM API calls fail."""
    pass


class DatabaseError(AgentPlatformError):
    """Raised when database operations fail."""
    pass


class ValidationError(AgentPlatformError):
    """Raised when input validation fails."""
    pass


class RateLimitError(AgentPlatformError):
    """Raised when rate limits are exceeded."""
    pass


class ConfigurationError(AgentPlatformError):
    """Raised when configuration is missing or invalid."""
    pass
