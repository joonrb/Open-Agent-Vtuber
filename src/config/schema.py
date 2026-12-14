"""Configuration schema using Pydantic.

Inspired by Nanobot's configuration schema.
Reference: references/nanobot/nanobot/config/schema.py
"""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    """LLM provider configuration."""

    name: str = "ollama"
    model: str = "qwen2.5:14b"
    api_key: str | None = None
    api_base: str = "http://localhost:11434"
    temperature: float = 0.7
    max_tokens: int | None = None
    timeout: float = 180.0  # Increased for larger model


class EmbeddingConfig(BaseModel):
    """Embedding provider configuration."""

    provider: str = "ollama"
    model: str = "nomic-embed-text"
    api_base: str = "http://localhost:11434"
    dimensions: int = 768


class MemoryConfig(BaseModel):
    """Memory system configuration."""

    db_path: str = "~/.agent/memory.db"
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    max_context_memories: int = 5
    min_relevance: float = 0.5
    vector_weight: float = 0.7  # For hybrid search


class IdentityConfig(BaseModel):
    """Agent identity/persona configuration."""

    name: str = "Assistant"
    description: str = "A helpful AI assistant"
    system_prompt: str = """You are a helpful AI assistant.
You help users with tasks by providing clear, accurate information and assistance.
When you don't know something, you say so honestly."""


class SecurityConfig(BaseModel):
    """Security and sandboxing configuration."""

    # File system restrictions
    restrict_to_workspace: bool = True
    allowed_paths: list[str] = Field(default_factory=list)

    # Command execution
    allow_shell: bool = True
    blocked_commands: list[str] = Field(default_factory=lambda: [
        r"\brm\s+-[rf]{1,2}\b",
        r"\bdel\s+/[fq]\b",
        r"\b(format|mkfs|diskpart)\b",
        r"\bdd\s+if=",
        r"\b(shutdown|reboot|poweroff)\b",
    ])
    shell_timeout: float = 60.0

    # Network restrictions
    allow_network: bool = True
    blocked_domains: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    """Main agent configuration."""

    # Core settings
    max_iterations: int = 20
    workspace_dir: str = "~/.agent"

    # Sub-configurations
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    identity: IdentityConfig = Field(default_factory=IdentityConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


class ChannelConfig(BaseModel):
    """Base configuration for channels."""

    enabled: bool = False


class TelegramConfig(ChannelConfig):
    """Telegram channel configuration."""

    bot_token: str | None = None
    allowed_users: list[str] = Field(default_factory=list)
    blocked_users: list[str] = Field(default_factory=list)
    # Polling vs webhook
    use_polling: bool = True
    webhook_url: str | None = None
    webhook_port: int = 8443
    # Message settings
    parse_mode: str = "Markdown"
    max_message_length: int = 4096
    # Custom messages
    start_message: str = "Hello! I'm your AI assistant. Send me a message to chat."
    help_message: str = "Just send me a message and I'll respond. Use /start to restart."


class WhatsAppConfig(ChannelConfig):
    """WhatsApp Business Cloud API configuration."""

    phone_number_id: str | None = None  # WhatsApp Business Phone Number ID
    access_token: str | None = None      # Meta API access token
    webhook_verify_token: str | None = None  # For webhook verification
    app_secret: str | None = None        # For signature verification
    # Webhook server settings
    webhook_host: str = "0.0.0.0"
    webhook_port: int = 8080
    webhook_path: str = "/webhook"
    # User restrictions
    allowed_users: list[str] = Field(default_factory=list)
    blocked_users: list[str] = Field(default_factory=list)


class DiscordConfig(ChannelConfig):
    """Discord channel configuration."""

    bot_token: str | None = None
    allowed_guilds: list[str] = Field(default_factory=list)


class ChannelsConfig(BaseModel):
    """All channel configurations."""

    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    whatsapp: WhatsAppConfig = Field(default_factory=WhatsAppConfig)
    discord: DiscordConfig = Field(default_factory=DiscordConfig)


class Config(BaseModel):
    """Root configuration."""

    agent: AgentConfig = Field(default_factory=AgentConfig)
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)

    # Additional metadata
    config_version: str = "1.0"

    def get_workspace_path(self) -> Path:
        """Get the resolved workspace directory path."""
        return Path(self.agent.workspace_dir).expanduser()

    def get_memory_db_path(self) -> Path:
        """Get the resolved memory database path."""
        path = Path(self.agent.memory.db_path).expanduser()
        if not path.is_absolute():
            path = self.get_workspace_path() / path
        return path
