"""LiteLLM-based provider implementation.

Inspired by Nanobot's litellm_provider.py
Reference: references/nanobot/nanobot/providers/litellm_provider.py

LiteLLM provides a unified interface to 100+ LLM providers:
- OpenAI, Anthropic, Google, Azure, etc.
- Automatic model routing and fallbacks
- Consistent tool calling format
"""

import json
import os
from typing import Any, AsyncIterator

import litellm
from litellm import acompletion

from .base import (
    LLMProvider,
    LLMResponse,
    Message,
    StreamChunk,
    ToolCall,
    ToolDefinition,
)


# Disable LiteLLM's verbose logging by default
litellm.suppress_debug_info = True


class LiteLLMProvider(LLMProvider):
    """LLM provider using LiteLLM for multi-provider support.

    Supports:
    - OpenAI (gpt-4, gpt-3.5-turbo, etc.)
    - Anthropic (claude-3-opus, claude-3-sonnet, etc.)
    - Google (gemini-pro, gemini-1.5-pro, etc.)
    - Azure OpenAI
    - Local models via Ollama, vLLM, etc.
    - And many more...

    The model parameter should include the provider prefix:
    - "openai/gpt-4"
    - "anthropic/claude-3-opus-20240229"
    - "ollama/llama2"
    """

    def __init__(
        self,
        default_model: str = "ollama/qwen2.5:7b",
        api_key: str | None = None,
        api_base: str | None = "http://localhost:11434",
        timeout: float = 120.0,
        max_retries: int = 2,
    ):
        """Initialize the LiteLLM provider.

        Args:
            default_model: Default model to use if not specified (defaults to local Ollama)
            api_key: API key (or set via environment variable)
            api_base: Custom API base URL (defaults to Ollama local server)
            timeout: Request timeout in seconds
            max_retries: Number of retries on failure
        """
        self.default_model = default_model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout
        self.max_retries = max_retries

        # Set API key in environment if provided (not needed for Ollama)
        if api_key:
            self._setup_api_key(self._resolve_model(default_model), api_key)

    def _setup_api_key(self, model: str, api_key: str) -> None:
        """Set up API key based on model provider."""
        provider = model.split("/")[0] if "/" in model else "openai"

        env_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google": "GOOGLE_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "azure": "AZURE_API_KEY",
            "cohere": "COHERE_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
        }

        env_var = env_map.get(provider, "OPENAI_API_KEY")
        os.environ[env_var] = api_key

    def _resolve_model(self, model: str | None) -> str:
        """Resolve model name, applying defaults and prefixes."""
        model = model or self.default_model

        # If no prefix, infer provider from model name
        if "/" not in model:
            # Common model name mappings
            if model.startswith("gpt-"):
                return f"openai/{model}"
            elif model.startswith("claude-"):
                return f"anthropic/{model}"
            elif model.startswith("gemini-"):
                return f"gemini/{model}"
            # Ollama models (qwen, llama, mistral, deepseek, phi, etc.)
            elif any(model.startswith(p) for p in [
                "qwen", "llama", "mistral", "deepseek", "phi", "codellama",
                "orca", "vicuna", "dolphin", "neural-chat", "starling",
            ]):
                return f"ollama/{model}"
            else:
                # Default to ollama for local-first approach
                return f"ollama/{model}"

        return model

    def _is_ollama(self, model: str) -> bool:
        """Check if model is an Ollama model."""
        return model.startswith("ollama/")

    async def chat(
        self,
        messages: list[Message],
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a chat completion request via LiteLLM."""
        model = self._resolve_model(model)
        messages_dict = self.messages_to_dict(messages)

        # Build request kwargs
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages_dict,
            "temperature": temperature,
            "timeout": self.timeout,
            "num_retries": self.max_retries,
        }

        if max_tokens:
            request_kwargs["max_tokens"] = max_tokens

        if self.api_base and not (model.startswith("gemini/") and self.api_base == "http://localhost:11434"):
            request_kwargs["api_base"] = self.api_base

        if tools:
            request_kwargs["tools"] = [t.to_openai_format() for t in tools]

        # Merge any additional kwargs
        request_kwargs.update(kwargs)

        # Make the API call
        response = await acompletion(**request_kwargs)

        # Parse the response
        choice = response.choices[0]
        message = choice.message

        # Extract tool calls if present
        tool_calls = []
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tc in message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {"raw": tc.function.arguments}

                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                ))

        # Handle case where model outputs tool call JSON in content (common with local models)
        # This can happen even after tool execution when model outputs JSON instead of text
        content = message.content
        if content and not tool_calls:
            extracted = self._extract_tool_call_from_content(content)
            if extracted:
                tool_calls = [extracted]
                content = None  # Clear content since it was a tool call

        # Extract reasoning content if present (for reasoning models)
        reasoning = None
        if hasattr(message, "reasoning_content"):
            reasoning = message.reasoning_content

        # Build usage dict
        usage = None
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            reasoning=reasoning,
            finish_reason=choice.finish_reason,
            usage=usage,
        )

    def _extract_tool_call_from_content(self, content: str) -> ToolCall | None:
        """Extract a tool call from content if model output JSON instead of using tool_calls.

        Some local models (like qwen2.5) sometimes output tool calls as raw JSON
        in the content field instead of using the proper tool_calls structure.

        Args:
            content: The content string to check

        Returns:
            ToolCall if found, None otherwise
        """
        import re
        import uuid

        content = content.strip()

        # Try to find JSON object in content
        # Pattern 1: Raw JSON object with "id", "type", "function"
        if '"function"' in content and '"name"' in content:
            try:
                # Try to parse as JSON directly
                data = json.loads(content)
                if isinstance(data, dict) and "function" in data:
                    func = data["function"]
                    return ToolCall(
                        id=data.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                        name=func.get("name", ""),
                        arguments=func.get("arguments", {}) if isinstance(func.get("arguments"), dict)
                                  else json.loads(func.get("arguments", "{}")),
                    )
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

        # Pattern 2: JSON with just function name and arguments
        # e.g., {"name": "shell.pwd", "arguments": {}}
        if '"name"' in content and ('"arguments"' in content or content.count('{') >= 1):
            try:
                data = json.loads(content)
                if isinstance(data, dict) and "name" in data:
                    args = data.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args) if args else {}
                    return ToolCall(
                        id=f"call_{uuid.uuid4().hex[:24]}",
                        name=data["name"],
                        arguments=args,
                    )
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

        # Pattern 3: Look for JSON embedded in text
        # Find JSON objects in the content
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        matches = re.findall(json_pattern, content)

        for match in matches:
            try:
                data = json.loads(match)
                # Check if it looks like a tool call
                if isinstance(data, dict):
                    if "function" in data and "name" in data.get("function", {}):
                        func = data["function"]
                        args = func.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args) if args else {}
                        return ToolCall(
                            id=data.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                            name=func["name"],
                            arguments=args,
                        )
                    elif "name" in data and ("arguments" in data or "." in data.get("name", "")):
                        # Looks like a function call with dotted name
                        args = data.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args) if args else {}
                        return ToolCall(
                            id=f"call_{uuid.uuid4().hex[:24]}",
                            name=data["name"],
                            arguments=args,
                        )
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

        return None

    async def chat_stream(
        self,
        messages: list[Message],
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a chat completion response."""
        model = self._resolve_model(model)
        messages_dict = self.messages_to_dict(messages)

        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages_dict,
            "temperature": temperature,
            "timeout": self.timeout,
            "num_retries": self.max_retries,
            "stream": True,
        }

        if max_tokens:
            request_kwargs["max_tokens"] = max_tokens

        if self.api_base and not (model.startswith("gemini/") and self.api_base == "http://localhost:11434"):
            request_kwargs["api_base"] = self.api_base

        if tools:
            request_kwargs["tools"] = [t.to_openai_format() for t in tools]

        request_kwargs.update(kwargs)

        response = await acompletion(**request_kwargs)

        async for chunk in response:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            finish_reason = chunk.choices[0].finish_reason

            # Extract content delta
            content = getattr(delta, "content", None)

            # Extract tool call deltas
            tool_call_delta = None
            if hasattr(delta, "tool_calls") and delta.tool_calls:
                tc = delta.tool_calls[0]
                tool_call_delta = {
                    "id": getattr(tc, "id", None),
                    "name": getattr(tc.function, "name", None) if tc.function else None,
                    "arguments": getattr(tc.function, "arguments", None) if tc.function else None,
                }

            yield StreamChunk(
                content=content,
                tool_call_delta=tool_call_delta,
                is_final=finish_reason is not None,
                finish_reason=finish_reason,
            )

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Count tokens using tiktoken."""
        try:
            import tiktoken

            model = self._resolve_model(model)
            # Strip provider prefix for tiktoken
            model_name = model.split("/")[-1] if "/" in model else model

            try:
                encoding = tiktoken.encoding_for_model(model_name)
            except KeyError:
                # Fall back to cl100k_base for unknown models
                encoding = tiktoken.get_encoding("cl100k_base")

            return len(encoding.encode(text))

        except ImportError:
            # Rough estimate if tiktoken not available
            return len(text) // 4
