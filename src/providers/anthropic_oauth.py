"""Anthropic OAuth Provider.

Uses Claude Pro/Max subscription OAuth tokens for API access.
Handles token storage, refresh, and API calls.

Token sources:
1. Claude Code credentials (~/.claude/.credentials.json)
2. Environment variable (CLAUDE_CODE_OAUTH_TOKEN)
3. Manual setup-token paste
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import secrets
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from .base import (
    LLMProvider,
    LLMResponse,
    Message,
    MessageRole,
    ToolCall,
    ToolDefinition,
    ImageContent,
    DocumentContent,
)

logger = logging.getLogger(__name__)

# OAuth Configuration
OAUTH_CLIENT_ID = os.getenv("ANTHROPIC_OAUTH_CLIENT_ID", "")
OAUTH_AUTHORIZE_URL = "https://claude.ai/oauth/authorize"
OAUTH_TOKEN_URL = "https://console.anthropic.com/v1/oauth/token"
OAUTH_REDIRECT_URI = "http://127.0.0.1:9999/oauth/callback"
API_BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"
OAUTH_BETA_HEADER = "oauth-2025-04-20"
WEB_SEARCH_BETA_HEADER = "web-search-2025-03-05"

# Token refresh buffer (refresh if expires within this many seconds)
TOKEN_REFRESH_BUFFER = 300  # 5 minutes


@dataclass
class OAuthCredentials:
    """OAuth credentials container."""

    access_token: str
    refresh_token: str
    expires_at: int  # Unix timestamp in milliseconds
    scopes: list[str]
    subscription_type: str = "unknown"
    rate_limit_tier: str = "default"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OAuthCredentials:
        """Create from dictionary."""
        return cls(
            access_token=data["accessToken"],
            refresh_token=data["refreshToken"],
            expires_at=data["expiresAt"],
            scopes=data.get("scopes", []),
            subscription_type=data.get("subscriptionType", "unknown"),
            rate_limit_tier=data.get("rateLimitTier", "default"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "accessToken": self.access_token,
            "refreshToken": self.refresh_token,
            "expiresAt": self.expires_at,
            "scopes": self.scopes,
            "subscriptionType": self.subscription_type,
            "rateLimitTier": self.rate_limit_tier,
        }

    def is_expired(self) -> bool:
        """Check if token is expired or expiring soon."""
        now_ms = int(time.time() * 1000)
        buffer_ms = TOKEN_REFRESH_BUFFER * 1000
        return now_ms >= (self.expires_at - buffer_ms)

    def expires_in_seconds(self) -> int:
        """Get seconds until expiration."""
        now_ms = int(time.time() * 1000)
        return max(0, (self.expires_at - now_ms) // 1000)


class OAuthTokenManager:
    """Manages OAuth token storage and refresh."""

    # Possible credential locations
    CLAUDE_CODE_CREDS = Path.home() / ".claude" / ".credentials.json"
    AGENT_CREDS = Path.home() / ".agent" / "oauth_credentials.json"

    def __init__(self, credentials_path: Path | None = None):
        """Initialize token manager.

        Args:
            credentials_path: Custom path for credentials storage
        """
        self.credentials_path = credentials_path or self.AGENT_CREDS
        self._credentials: OAuthCredentials | None = None
        self._http_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        return self._http_client

    async def close(self):
        """Close HTTP client."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

    def load_credentials(self) -> OAuthCredentials | None:
        """Load credentials from file or environment.

        Priority:
        1. Environment variable CLAUDE_CODE_OAUTH_TOKEN
        2. Claude Code credentials file (freshest - updated by claude login)
        3. Agent credentials file (cached copy)
        """
        # Check environment variable first
        env_token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
        if env_token:
            logger.info("Using OAuth token from environment variable")
            # Environment token is just access token, no refresh
            return OAuthCredentials(
                access_token=env_token,
                refresh_token="",
                expires_at=int(time.time() * 1000) + (24 * 60 * 60 * 1000),  # 24h
                scopes=["user:inference"],
                subscription_type="env",
            )

        # Check Claude Code credentials FIRST (freshest source)
        if self.CLAUDE_CODE_CREDS.exists():
            try:
                data = json.loads(self.CLAUDE_CODE_CREDS.read_text())
                if "claudeAiOauth" in data:
                    data = data["claudeAiOauth"]
                self._credentials = OAuthCredentials.from_dict(data)
                logger.info(f"Loaded credentials from Claude Code: {self.CLAUDE_CODE_CREDS}")
                return self._credentials
            except Exception as e:
                logger.warning(f"Failed to load Claude Code credentials: {e}")

        # Fall back to agent credentials file (cached)
        if self.credentials_path.exists():
            try:
                data = json.loads(self.credentials_path.read_text())
                if "claudeAiOauth" in data:
                    data = data["claudeAiOauth"]
                self._credentials = OAuthCredentials.from_dict(data)
                logger.info(f"Loaded credentials from {self.credentials_path}")
                return self._credentials
            except Exception as e:
                logger.warning(f"Failed to load credentials from {self.credentials_path}: {e}")

        return None

    def save_credentials(self, credentials: OAuthCredentials):
        """Save credentials to file."""
        self.credentials_path.parent.mkdir(parents=True, exist_ok=True)

        data = {"claudeAiOauth": credentials.to_dict()}
        self.credentials_path.write_text(json.dumps(data, indent=2))

        # Set secure permissions (Unix only)
        try:
            os.chmod(self.credentials_path, 0o600)
        except (OSError, AttributeError):
            pass

        self._credentials = credentials
        logger.info(f"Saved credentials to {self.credentials_path}")

    async def refresh_token(self, credentials: OAuthCredentials) -> OAuthCredentials | None:
        """Refresh an expired access token.

        Args:
            credentials: Current credentials with refresh token

        Returns:
            New credentials or None if refresh failed
        """
        if not OAUTH_CLIENT_ID:
            logger.warning("OAuth refresh requires ANTHROPIC_OAUTH_CLIENT_ID")
            return None

        if not credentials.refresh_token:
            logger.warning("No refresh token available")
            return None

        client = await self._get_client()

        try:
            response = await client.post(
                OAUTH_TOKEN_URL,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": credentials.refresh_token,
                    "client_id": OAUTH_CLIENT_ID,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            response.raise_for_status()

            data = response.json()

            # Calculate expiration (usually expires_in is in seconds)
            expires_in = data.get("expires_in", 3600)
            expires_at = int(time.time() * 1000) + (expires_in * 1000)

            new_credentials = OAuthCredentials(
                access_token=data["access_token"],
                refresh_token=data.get("refresh_token", credentials.refresh_token),
                expires_at=expires_at,
                scopes=credentials.scopes,
                subscription_type=credentials.subscription_type,
                rate_limit_tier=credentials.rate_limit_tier,
            )

            # Save the refreshed credentials
            self.save_credentials(new_credentials)

            logger.info(f"Token refreshed, expires in {expires_in}s")
            return new_credentials

        except httpx.HTTPStatusError as e:
            logger.error(f"Token refresh failed: {e.response.status_code}")
            return None
        except Exception as e:
            logger.error(f"Token refresh error: {e}")
            return None

    async def get_valid_token(self) -> str | None:
        """Get a valid access token, refreshing if needed.

        Returns:
            Valid access token or None
        """
        credentials = self._credentials or self.load_credentials()

        if not credentials:
            logger.error("No credentials available")
            return None

        # Check if token needs refresh
        if credentials.is_expired():
            logger.info("Token expired, attempting refresh...")
            credentials = await self.refresh_token(credentials)
            if not credentials:
                return None

        return credentials.access_token

    def get_status(self) -> dict[str, Any]:
        """Get current authentication status."""
        credentials = self._credentials or self.load_credentials()

        if not credentials:
            return {
                "authenticated": False,
                "error": "No credentials found",
            }

        return {
            "authenticated": True,
            "subscription_type": credentials.subscription_type,
            "expires_in_seconds": credentials.expires_in_seconds(),
            "is_expired": credentials.is_expired(),
            "scopes": credentials.scopes,
            "rate_limit_tier": credentials.rate_limit_tier,
        }


class OAuthLoginFlow:
    """Handles the OAuth login flow with PKCE."""

    def __init__(self, token_manager: OAuthTokenManager):
        self.token_manager = token_manager
        self._code_verifier: str | None = None

    def _generate_pkce(self) -> tuple[str, str]:
        """Generate PKCE code verifier and challenge."""
        # Generate random verifier
        verifier = secrets.token_urlsafe(32)

        # Create challenge (SHA256 hash, base64url encoded)
        challenge = hashlib.sha256(verifier.encode()).digest()
        challenge_b64 = base64.urlsafe_b64encode(challenge).rstrip(b"=").decode()

        return verifier, challenge_b64

    def get_authorization_url(self) -> tuple[str, str]:
        """Get the authorization URL for user login.

        Returns:
            Tuple of (authorization_url, state)
        """
        if not OAUTH_CLIENT_ID:
            raise RuntimeError("OAuth login requires ANTHROPIC_OAUTH_CLIENT_ID")
        self._code_verifier, code_challenge = self._generate_pkce()
        state = secrets.token_urlsafe(16)

        params = {
            "response_type": "code",
            "client_id": OAUTH_CLIENT_ID,
            "redirect_uri": OAUTH_REDIRECT_URI,
            "scope": "user:inference user:profile",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }

        url = f"{OAUTH_AUTHORIZE_URL}?{urlencode(params)}"
        return url, state

    async def exchange_code(self, code: str) -> OAuthCredentials | None:
        """Exchange authorization code for tokens.

        Args:
            code: Authorization code from callback

        Returns:
            Credentials or None if exchange failed
        """
        if not self._code_verifier:
            logger.error("No code verifier - call get_authorization_url first")
            return None

        client = await self.token_manager._get_client()

        try:
            response = await client.post(
                OAUTH_TOKEN_URL,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": OAUTH_REDIRECT_URI,
                    "client_id": OAUTH_CLIENT_ID,
                    "code_verifier": self._code_verifier,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            response.raise_for_status()

            data = response.json()

            expires_in = data.get("expires_in", 3600)
            expires_at = int(time.time() * 1000) + (expires_in * 1000)

            credentials = OAuthCredentials(
                access_token=data["access_token"],
                refresh_token=data.get("refresh_token", ""),
                expires_at=expires_at,
                scopes=data.get("scope", "").split() if isinstance(data.get("scope"), str) else [],
                subscription_type="oauth",
            )

            # Save credentials
            self.token_manager.save_credentials(credentials)

            return credentials

        except httpx.HTTPStatusError as e:
            logger.error(f"Code exchange failed: {e.response.status_code}")
            return None
        except Exception as e:
            logger.error(f"Code exchange error: {e}")
            return None

    def start_login(self, open_browser: bool = True) -> str:
        """Start the login flow.

        Args:
            open_browser: Whether to automatically open the browser

        Returns:
            Authorization URL
        """
        url, state = self.get_authorization_url()

        if open_browser:
            webbrowser.open(url)

        return url


class AnthropicOAuthProvider(LLMProvider):
    """Anthropic provider using OAuth tokens or API keys.

    Supports two authentication modes:
    1. API key (ANTHROPIC_API_KEY env var) - works with all models
    2. OAuth token (Claude Pro/Max subscription) - fallback

    Supports Claude's native web search tool.
    """

    def __init__(
        self,
        default_model: str = "claude-haiku-4-5-20251001",
        credentials_path: Path | None = None,
        timeout: float = 120.0,
        enable_web_search: bool = False,
        web_search_max_uses: int = 5,
        api_key: str | None = None,
    ):
        """Initialize Anthropic provider.

        Args:
            default_model: Default model to use
            credentials_path: Custom path for credentials
            timeout: Request timeout in seconds
            enable_web_search: Enable Claude's native web search tool
            web_search_max_uses: Maximum web searches per request
            api_key: Anthropic API key (overrides env var and OAuth)
        """
        self.default_model = default_model
        self.timeout = timeout
        self.enable_web_search = enable_web_search
        self.web_search_max_uses = web_search_max_uses
        self.token_manager = OAuthTokenManager(credentials_path)
        self._http_client: httpx.AsyncClient | None = None

        # API key takes priority over OAuth
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if self._api_key:
            logger.info("Using Anthropic API key authentication")
        else:
            logger.info("Using OAuth token authentication")

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=self.timeout)
        return self._http_client

    async def close(self):
        """Close HTTP client."""
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None
        await self.token_manager.close()

    def _convert_messages(self, messages: list[Message]) -> tuple[str | None, list[dict]]:
        """Convert messages to Anthropic format.

        Supports multimodal content including images and documents.

        Returns:
            Tuple of (system_prompt, messages_list)
        """
        system_prompt = None
        anthropic_messages = []

        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_prompt = msg.content
            elif msg.role == MessageRole.USER:
                # Check for multimodal content (images/documents)
                if msg.images or msg.documents:
                    content: list[dict[str, Any]] = []

                    # Add images first
                    if msg.images:
                        for img in msg.images:
                            content.append({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": img.media_type,
                                    "data": img.data,
                                },
                            })

                    # Add documents (PDFs)
                    if msg.documents:
                        for doc in msg.documents:
                            content.append({
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": doc.media_type,
                                    "data": doc.data,
                                },
                            })

                    # Add text content if present
                    if msg.content:
                        content.append({"type": "text", "text": msg.content})

                    anthropic_messages.append({
                        "role": "user",
                        "content": content,
                    })
                else:
                    # Simple text message
                    anthropic_messages.append({
                        "role": "user",
                        "content": msg.content,
                    })
            elif msg.role == MessageRole.ASSISTANT:
                content: list[dict[str, Any]] = []

                if msg.content:
                    content.append({"type": "text", "text": msg.content})

                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        # Convert tool name to Anthropic format (dots to underscores)
                        safe_name = tc.name.replace(".", "_")
                        content.append({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": safe_name,
                            "input": tc.arguments,
                        })

                if content:
                    # Anthropic requires content to be a list when tool_use blocks are present
                    # For simple text-only responses, a string is also acceptable
                    if msg.tool_calls:
                        # Must be a list when there are tool calls
                        anthropic_messages.append({
                            "role": "assistant",
                            "content": content,
                        })
                    elif len(content) == 1 and content[0]["type"] == "text":
                        # Simple text can be a string
                        anthropic_messages.append({
                            "role": "assistant",
                            "content": content[0]["text"],
                        })
                    else:
                        anthropic_messages.append({
                            "role": "assistant",
                            "content": content,
                        })
            elif msg.role == MessageRole.TOOL:
                anthropic_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content,
                    }],
                })

        return system_prompt, anthropic_messages

    def _convert_tools(self, tools: list[ToolDefinition] | None, include_web_search: bool = False) -> list[dict] | None:
        """Convert tools to Anthropic format.

        Args:
            tools: Custom tool definitions
            include_web_search: Whether to include Claude's native web search tool

        Returns:
            List of Anthropic tool definitions or None
        """
        anthropic_tools = []

        # Add Claude's native web search tool if enabled
        if include_web_search:
            anthropic_tools.append({
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": self.web_search_max_uses,
            })

        # Add custom tools
        if tools:
            for tool in tools:
                # Anthropic requires tool names to match ^[a-zA-Z0-9_-]{1,128}$
                # Convert dots to underscores
                safe_name = tool.name.replace(".", "_")
                anthropic_tools.append({
                    "name": safe_name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })

        return anthropic_tools if anthropic_tools else None

    async def chat(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tools: list[ToolDefinition] | None = None,
        enable_web_search: bool | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Send a chat request to Claude.

        Args:
            messages: Conversation messages
            model: Model to use (defaults to default_model)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            tools: Available tools
            enable_web_search: Override web search setting for this call
            **kwargs: Additional parameters

        Returns:
            Provider response
        """
        # Determine authentication mode
        using_api_key = bool(self._api_key)
        if using_api_key:
            auth_header = f"x-api-key"
            auth_value = self._api_key
        else:
            access_token = await self.token_manager.get_valid_token()
            if not access_token:
                raise RuntimeError(
                    "No valid authentication available. Either:\n"
                    "  1. Set ANTHROPIC_API_KEY environment variable, or\n"
                    "  2. Run 'agent auth login' for OAuth authentication."
                )
            auth_header = "Authorization"
            auth_value = f"Bearer {access_token}"

        # Prepare request
        model = model or self.default_model
        system_prompt, anthropic_messages = self._convert_messages(messages)

        # Determine if web search should be included
        use_web_search = enable_web_search if enable_web_search is not None else self.enable_web_search
        anthropic_tools = self._convert_tools(tools, include_web_search=use_web_search)

        request_body: dict[str, Any] = {
            "model": model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if system_prompt:
            request_body["system"] = system_prompt

        if anthropic_tools:
            request_body["tools"] = anthropic_tools

        # Build headers
        headers: dict[str, str] = {
            "anthropic-version": API_VERSION,
            "Content-Type": "application/json",
        }

        if using_api_key:
            headers["x-api-key"] = self._api_key
            # Add web search beta if needed (no OAuth beta needed for API keys)
            beta_headers = []
            if use_web_search:
                beta_headers.append(WEB_SEARCH_BETA_HEADER)
            if beta_headers:
                headers["anthropic-beta"] = ",".join(beta_headers)
        else:
            headers["Authorization"] = f"Bearer {auth_value}" if not auth_value.startswith("Bearer") else auth_value
            # OAuth requires its beta header
            beta_headers = [OAUTH_BETA_HEADER]
            if use_web_search:
                beta_headers.append(WEB_SEARCH_BETA_HEADER)
            headers["anthropic-beta"] = ",".join(beta_headers)

        # Make request
        client = await self._get_client()

        try:
            response = await client.post(
                f"{API_BASE_URL}/messages",
                json=request_body,
                headers=headers,
            )
            response.raise_for_status()

            data = response.json()

            # Parse response
            content = ""
            tool_calls = []
            web_search_results = []

            for block in data.get("content", []):
                if block["type"] == "text":
                    content += block["text"]
                elif block["type"] == "tool_use":
                    # Convert underscores back to dots for tool names
                    tool_name = block["name"]
                    # Only convert if it looks like our skill naming (e.g., search_web -> search.web)
                    if "_" in tool_name and "." not in tool_name:
                        parts = tool_name.split("_", 1)
                        if len(parts) == 2:
                            tool_name = f"{parts[0]}.{parts[1]}"
                    tool_calls.append(ToolCall(
                        id=block["id"],
                        name=tool_name,
                        arguments=block["input"],
                    ))
                elif block["type"] == "server_tool_use":
                    # Claude's server-side tools (like web_search) are handled automatically
                    # Log for debugging but no action needed
                    logger.debug(f"Server tool use: {block.get('name')}")
                elif block["type"] == "web_search_tool_result":
                    # Web search results from Claude's native search
                    # These are already incorporated into Claude's response
                    search_results = block.get("content", [])
                    for result in search_results:
                        if result.get("type") == "web_search_result":
                            web_search_results.append({
                                "title": result.get("title", ""),
                                "url": result.get("url", ""),
                                "snippet": result.get("encrypted_content", ""),
                            })
                    logger.debug(f"Web search returned {len(search_results)} results")

            # Build response content
            final_content = content if content else None

            return LLMResponse(
                content=final_content,
                tool_calls=tool_calls if tool_calls else [],
                finish_reason=data.get("stop_reason"),
                usage={
                    "input_tokens": data.get("usage", {}).get("input_tokens", 0),
                    "output_tokens": data.get("usage", {}).get("output_tokens", 0),
                },
            )

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401 and not using_api_key:
                # OAuth token might be invalid, try refresh
                logger.warning("Got 401, attempting token refresh...")
                credentials = self.token_manager.load_credentials()
                if credentials:
                    new_creds = await self.token_manager.refresh_token(credentials)
                    if new_creds:
                        # Retry with new token
                        return await self.chat(messages, model, temperature, max_tokens, tools, **kwargs)
                raise RuntimeError("Authentication failed. Run 'agent auth login' to re-authenticate.")
            raise RuntimeError(f"API error: {e.response.status_code}")
        except Exception as e:
            raise RuntimeError(f"Request failed: {e}")

    async def chat_stream(
        self,
        messages: list[Message],
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs,
    ):
        """Stream chat responses (not implemented for OAuth provider).

        Falls back to non-streaming chat.
        """
        # For simplicity, just yield the full response
        response = await self.chat(messages, model, temperature, max_tokens, tools, **kwargs)
        yield response

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Estimate token count.

        Uses a simple approximation (4 chars per token).
        """
        # Simple approximation - Claude uses ~4 chars per token on average
        return len(text) // 4

    def get_status(self) -> dict[str, Any]:
        """Get authentication status."""
        if self._api_key:
            return {
                "authenticated": True,
                "auth_mode": "api_key",
                "subscription_type": "api_key",
            }
        return self.token_manager.get_status()


# Convenience functions for CLI usage

def check_oauth_status() -> dict[str, Any]:
    """Check current OAuth authentication status."""
    manager = OAuthTokenManager()
    return manager.get_status()


async def test_oauth_connection() -> bool:
    """Test the OAuth connection with a simple API call."""
    provider = AnthropicOAuthProvider()

    try:
        response = await provider.chat(
            messages=[Message(role=MessageRole.USER, content="Say 'hello' in one word.")],
            max_tokens=10,
        )
        await provider.close()
        return bool(response.content)
    except Exception as e:
        logger.error(f"Connection test failed: {e}")
        await provider.close()
        return False
