"""
LLM provider factory.
Supports model switching between OpenAI and Groq.
"""
from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from backend.core.config import settings
from backend.core.exceptions import ConfigurationError, LLMError
from backend.core.logging import get_logger

logger = get_logger(__name__)


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.7,
    streaming: bool = False,
    max_tokens: int = 4096,
) -> BaseChatModel:
    """
    Factory function to create an LLM instance based on provider config.

    Args:
        provider: 'openai' or 'groq'. Defaults to settings.DEFAULT_LLM_PROVIDER.
        model: Model name override. Defaults to provider's default model.
        temperature: Sampling temperature (0.0-2.0).
        streaming: Enable streaming responses.
        max_tokens: Maximum tokens in response.

    Returns:
        Configured chat model instance.

    Raises:
        ConfigurationError: If required API keys are missing.
        LLMError: If provider is unknown.
    """
    provider = provider or settings.DEFAULT_LLM_PROVIDER

    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise ConfigurationError("OPENAI_API_KEY is not set")
        model_name = model or settings.DEFAULT_MODEL
        logger.info("llm_created", provider="openai", model=model_name)
        return ChatOpenAI(
            api_key=settings.OPENAI_API_KEY,
            model=model_name,
            temperature=temperature,
            streaming=streaming,
            max_tokens=max_tokens,
        )

    elif provider == "groq":
        if not settings.GROQ_API_KEY:
            raise ConfigurationError("GROQ_API_KEY is not set")
        try:
            from langchain_groq import ChatGroq
            model_name = model or settings.GROQ_MODEL
            logger.info("llm_created", provider="groq", model=model_name)
            return ChatGroq(
                api_key=settings.GROQ_API_KEY,
                model_name=model_name,
                temperature=temperature,
                streaming=streaming,
                max_tokens=max_tokens,
            )
        except ImportError:
            # Fall back to Groq via OpenAI-compatible API
            logger.warning("langchain_groq_not_available", fallback="openai_compat")
            model_name = model or settings.GROQ_MODEL
            return ChatOpenAI(
                api_key=settings.GROQ_API_KEY,
                base_url="https://api.groq.com/openai/v1",
                model=model_name,
                temperature=temperature,
                streaming=streaming,
                max_tokens=max_tokens,
            )

    else:
        raise LLMError(f"Unknown LLM provider: '{provider}'. Choose 'openai' or 'groq'.")


def get_embedding_model(provider: Optional[str] = None):
    """
    Get an embedding model instance.

    Args:
        provider: 'openai' (only provider with embeddings currently).

    Returns:
        Embedding model instance.
    """
    from langchain_openai import OpenAIEmbeddings

    if not settings.OPENAI_API_KEY:
        raise ConfigurationError("OPENAI_API_KEY is required for embeddings")

    return OpenAIEmbeddings(
        api_key=settings.OPENAI_API_KEY,
        model="text-embedding-3-small",
    )
