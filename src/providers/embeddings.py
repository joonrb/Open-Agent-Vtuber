"""Embedding providers for semantic search.

Supports:
- Ollama local embeddings (default)
- LiteLLM embeddings (OpenAI, etc.)
- Sentence Transformers (fallback)
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class EmbeddingResult:
    """Result of an embedding operation."""
    embeddings: list[list[float]]
    model: str
    dimensions: int
    usage: dict[str, int] | None = None


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return the embedding dimensions for this provider."""
        pass

    @abstractmethod
    async def embed(self, texts: list[str]) -> EmbeddingResult:
        """Generate embeddings for a list of texts.

        Args:
            texts: List of strings to embed.

        Returns:
            EmbeddingResult with embeddings and metadata.
        """
        pass

    async def embed_single(self, text: str) -> list[float]:
        """Convenience method to embed a single text."""
        result = await self.embed([text])
        return result.embeddings[0]


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embedding provider using Ollama's local models.

    Recommended models:
    - nomic-embed-text (768 dims, good quality, ~274MB)
    - mxbai-embed-large (1024 dims, better quality, ~670MB)
    - all-minilm (384 dims, fast, ~45MB)
    """

    # Known model dimensions
    MODEL_DIMENSIONS = {
        "nomic-embed-text": 768,
        "mxbai-embed-large": 1024,
        "all-minilm": 384,
        "snowflake-arctic-embed": 1024,
        "bge-m3": 1024,
    }

    def __init__(
        self,
        model: str = "nomic-embed-text",
        api_base: str = "http://localhost:11434",
        timeout: float = 60.0,
    ):
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        self._dimensions: int | None = None

    @property
    def dimensions(self) -> int:
        if self._dimensions:
            return self._dimensions
        # Return known dimensions or default
        return self.MODEL_DIMENSIONS.get(self.model.split(":")[0], 768)

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        """Generate embeddings using Ollama API."""
        embeddings = []

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for text in texts:
                response = await client.post(
                    f"{self.api_base}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
                response.raise_for_status()
                data = response.json()
                embedding = data["embedding"]
                embeddings.append(embedding)

                # Cache dimensions from first response
                if self._dimensions is None:
                    self._dimensions = len(embedding)

        return EmbeddingResult(
            embeddings=embeddings,
            model=self.model,
            dimensions=self._dimensions or self.dimensions,
        )


class LiteLLMEmbeddingProvider(EmbeddingProvider):
    """Embedding provider using LiteLLM for multi-provider support.

    Supports OpenAI, Azure, Cohere, etc.
    """

    MODEL_DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        timeout: float = 60.0,
    ):
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    @property
    def dimensions(self) -> int:
        return self.MODEL_DIMENSIONS.get(self.model, 1536)

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        """Generate embeddings using LiteLLM."""
        import litellm

        response = await litellm.aembedding(
            model=self.model,
            input=texts,
            api_key=self.api_key,
            timeout=self.timeout,
        )

        embeddings = [item["embedding"] for item in response.data]

        usage = None
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return EmbeddingResult(
            embeddings=embeddings,
            model=self.model,
            dimensions=len(embeddings[0]) if embeddings else self.dimensions,
            usage=usage,
        )


def get_embedding_provider(
    provider: str = "ollama",
    model: str | None = None,
    **kwargs: Any,
) -> EmbeddingProvider:
    """Factory function to get an embedding provider.

    Args:
        provider: Provider type ("ollama", "litellm", "openai")
        model: Model name (provider-specific)
        **kwargs: Additional provider-specific arguments

    Returns:
        Configured EmbeddingProvider instance
    """
    if provider == "ollama":
        return OllamaEmbeddingProvider(
            model=model or "nomic-embed-text",
            **kwargs,
        )
    elif provider in ("litellm", "openai"):
        return LiteLLMEmbeddingProvider(
            model=model or "text-embedding-3-small",
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
