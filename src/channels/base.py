"""Base channel interface for multi-platform messaging.

Inspired by OpenClaw's channel registry and Nanobot's simple base class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Awaitable

from bus import MessageBus, InboundMessage, OutboundMessage


class ChannelStatus(str, Enum):
    """Channel connection status."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


@dataclass
class ChannelConfig:
    """Base configuration for channels."""
    name: str
    enabled: bool = True
    allowed_users: list[str] = field(default_factory=list)  # Empty = allow all
    blocked_users: list[str] = field(default_factory=list)
    rate_limit: int = 30  # Messages per minute
    max_message_length: int = 4096


@dataclass
class MediaAttachment:
    """Media attachment (image, document, etc.) in a message."""
    type: str  # "image", "document", "audio", "video"
    data: bytes  # Raw file data
    media_type: str  # MIME type, e.g., "image/jpeg", "application/pdf"
    filename: str | None = None
    file_id: str | None = None  # Platform-specific file ID


@dataclass
class ChannelMessage:
    """A message from a channel."""
    channel: str
    sender_id: str
    sender_name: str | None
    content: str
    message_id: str | None = None
    reply_to_id: str | None = None
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    attachments: list[MediaAttachment] = field(default_factory=list)  # Images, documents, etc.

    def to_inbound(self) -> InboundMessage:
        """Convert to bus InboundMessage."""
        return InboundMessage(
            channel=self.channel,
            sender_id=self.sender_id,
            content=self.content,
            metadata={
                "sender_name": self.sender_name,
                "message_id": self.message_id,
                "reply_to_id": self.reply_to_id,
                "timestamp": self.timestamp.isoformat(),
                **self.metadata,
            },
        )


class BaseChannel(ABC):
    """Abstract base class for channel adapters.

    Channels connect to external messaging platforms (Telegram, Discord, etc.)
    and bridge messages to/from the agent via the MessageBus.

    Lifecycle:
        1. __init__() - Configure the channel
        2. start() - Connect to platform, start listening
        3. on_message() - Handle incoming messages (calls bus.publish_inbound)
        4. send() - Send outgoing messages to platform
        5. stop() - Gracefully disconnect
    """

    def __init__(
        self,
        config: ChannelConfig,
        bus: MessageBus,
        on_message_callback: Callable[[ChannelMessage], Awaitable[str | None]] | None = None,
    ):
        """Initialize channel.

        Args:
            config: Channel configuration
            bus: Message bus for pub/sub
            on_message_callback: Optional callback for processing messages
                                 Returns response string or None
        """
        self.config = config
        self.bus = bus
        self.on_message_callback = on_message_callback
        self._status = ChannelStatus.DISCONNECTED
        self._message_count = 0
        self._last_error: str | None = None

    @property
    def name(self) -> str:
        """Channel name identifier."""
        return self.config.name

    @property
    def status(self) -> ChannelStatus:
        """Current connection status."""
        return self._status

    @property
    def is_connected(self) -> bool:
        """Whether channel is connected and ready."""
        return self._status == ChannelStatus.CONNECTED

    @abstractmethod
    async def start(self) -> None:
        """Connect to the platform and start listening.

        Should:
        - Establish connection to the platform
        - Set up message handlers
        - Update status to CONNECTED on success
        - Update status to ERROR on failure
        """
        pass

    @abstractmethod
    async def stop(self) -> None:
        """Gracefully disconnect from the platform.

        Should:
        - Close connections cleanly
        - Update status to DISCONNECTED
        """
        pass

    @abstractmethod
    async def send(
        self,
        recipient_id: str,
        content: str,
        reply_to_id: str | None = None,
        **kwargs: Any,
    ) -> bool:
        """Send a message to the platform.

        Args:
            recipient_id: Target user/chat ID
            content: Message content
            reply_to_id: Optional message ID to reply to
            **kwargs: Platform-specific options

        Returns:
            True if sent successfully, False otherwise
        """
        pass

    def is_allowed(self, sender_id: str) -> bool:
        """Check if a sender is allowed to interact.

        Args:
            sender_id: The sender's ID

        Returns:
            True if allowed, False if blocked
        """
        # Check blocklist first
        if sender_id in self.config.blocked_users:
            return False

        # If allowlist is empty, allow all (except blocked)
        if not self.config.allowed_users:
            return True

        # Check allowlist
        return sender_id in self.config.allowed_users

    async def handle_message(self, message: ChannelMessage) -> None:
        """Handle an incoming message from the platform.

        This is the main entry point for incoming messages.
        Override in subclasses for custom behavior.

        Args:
            message: The incoming message
        """
        # Check permissions
        if not self.is_allowed(message.sender_id):
            return

        self._message_count += 1

        # Publish to bus
        await self.bus.publish_inbound(message.to_inbound())

        # Call callback if provided
        if self.on_message_callback:
            try:
                response = await self.on_message_callback(message)
                if response:
                    await self.send(
                        recipient_id=message.sender_id,
                        content=response,
                        reply_to_id=message.message_id,
                    )
            except Exception as e:
                self._last_error = str(e)
                import logging
                logging.getLogger(__name__).exception(f"Error in message callback: {e}")

    async def send_outbound(self, message: OutboundMessage) -> bool:
        """Send an OutboundMessage from the bus.

        Args:
            message: Message from the bus

        Returns:
            True if sent successfully
        """
        return await self.send(
            recipient_id=message.recipient_id,
            content=message.content,
            **message.metadata,
        )

    def get_stats(self) -> dict[str, Any]:
        """Get channel statistics."""
        return {
            "name": self.name,
            "status": self._status.value,
            "message_count": self._message_count,
            "last_error": self._last_error,
        }
