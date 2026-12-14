"""LLM provider abstraction layer."""

from .base import LLMProvider, LLMResponse, ToolCall, Message, MessageRole, ImageContent, DocumentContent
from .litellm_provider import LiteLLMProvider
from .anthropic_oauth import (
    AnthropicOAuthProvider,
    OAuthTokenManager,
    OAuthLoginFlow,
    check_oauth_status,
    test_oauth_connection,
)
from .embeddings import (
    EmbeddingProvider,
    EmbeddingResult,
    OllamaEmbeddingProvider,
    LiteLLMEmbeddingProvider,
    get_embedding_provider,
)

__all__ = [
    "LLMProvider",
    "LLMResponse",
    "ToolCall",
    "Message",
    "MessageRole",
    "ImageContent",
    "DocumentContent",
    "LiteLLMProvider",
    "AnthropicOAuthProvider",
    "OAuthTokenManager",
    "OAuthLoginFlow",
    "check_oauth_status",
    "test_oauth_connection",
    "EmbeddingProvider",
    "EmbeddingResult",
    "OllamaEmbeddingProvider",
    "LiteLLMEmbeddingProvider",
    "get_embedding_provider",
]
