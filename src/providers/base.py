"""Base LLM provider interface.

Inspired by Nanobot's provider abstraction.
Reference: references/nanobot/nanobot/providers/base.py

Defines the contract for LLM providers with support for:
- Chat completion
- Tool/function calling
- Streaming responses
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator


class MessageRole(str, Enum):
    """Message roles in a conversation."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class ImageContent:
    """Image content for multimodal messages."""

    data: str  # Base64-encoded image data
    media_type: str  # e.g., "image/jpeg", "image/png", "image/webp", "image/gif"

    @classmethod
    def from_base64(cls, data: str, media_type: str) -> "ImageContent":
        """Create from base64-encoded data."""
        return cls(data=data, media_type=media_type)

    @classmethod
    def from_bytes(cls, data: bytes, media_type: str) -> "ImageContent":
        """Create from raw bytes."""
        import base64
        return cls(data=base64.standard_b64encode(data).decode(), media_type=media_type)


@dataclass
class DocumentContent:
    """Document/file content for multimodal messages."""

    data: str  # Base64-encoded document data
    media_type: str  # e.g., "application/pdf"
    filename: str | None = None

    @classmethod
    def from_base64(cls, data: str, media_type: str, filename: str | None = None) -> "DocumentContent":
        """Create from base64-encoded data."""
        return cls(data=data, media_type=media_type, filename=filename)

    @classmethod
    def from_bytes(cls, data: bytes, media_type: str, filename: str | None = None) -> "DocumentContent":
        """Create from raw bytes."""
        import base64
        return cls(data=base64.standard_b64encode(data).decode(), media_type=media_type, filename=filename)


@dataclass
class Message:
    """A message in the conversation."""

    role: MessageRole
    content: str
    name: str | None = None  # For tool messages, the tool name
    tool_call_id: str | None = None  # For tool result messages
    tool_calls: list["ToolCall"] | None = None  # For assistant messages with tool calls
    images: list[ImageContent] | None = None  # For multimodal messages with images
    documents: list[DocumentContent] | None = None  # For messages with document attachments


@dataclass
class ToolCall:
    """A tool/function call from the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolDefinition:
    """Definition of a tool the LLM can call."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema format

    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI function calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }


@dataclass
class LLMResponse:
    """Response from an LLM call."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None  # For reasoning models (DeepSeek-R1, etc.)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None  # token counts

    @property
    def has_tool_calls(self) -> bool:
        """Whether the response contains tool calls."""
        return len(self.tool_calls) > 0


@dataclass
class StreamChunk:
    """A chunk from a streaming response."""

    content: str | None = None
    tool_call_delta: dict[str, Any] | None = None
    is_final: bool = False
    finish_reason: str | None = None


class LLMProvider(ABC):
    """Abstract base class for LLM providers.

    Implementations should handle:
    - Model-specific API calls
    - Error handling and retries
    - Token counting (if available)
    """

    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a chat completion request.

        Args:
            messages: Conversation history
            model: Model to use (provider-specific)
            tools: Available tools for function calling
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens in response
            **kwargs: Provider-specific options

        Returns:
            LLMResponse with content and/or tool calls
        """
        ...

    @abstractmethod
    async def chat_stream(
        self,
        messages: list[Message],
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a chat completion response.

        Args:
            messages: Conversation history
            model: Model to use
            tools: Available tools
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            **kwargs: Provider-specific options

        Yields:
            StreamChunk objects as they arrive
        """
        ...

    @abstractmethod
    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Count tokens in text for the given model.

        Args:
            text: Text to count tokens for
            model: Model to use for tokenization

        Returns:
            Number of tokens
        """
        ...

    def messages_to_dict(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Convert Message objects to dict format for API calls."""
        result = []
        for msg in messages:
            d: dict[str, Any] = {
                "role": msg.role.value,
                "content": msg.content,
            }

            if msg.name:
                d["name"] = msg.name

            if msg.tool_call_id:
                d["tool_call_id"] = msg.tool_call_id

            if msg.tool_calls:
                import json
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        }
                    }
                    for tc in msg.tool_calls
                ]

            result.append(d)

        return result
