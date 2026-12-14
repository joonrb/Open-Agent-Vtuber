"""Multi-channel messaging system.

Provides adapters for different messaging platforms:
- Telegram
- WhatsApp Business
- Discord (planned)
- Slack (planned)
- Web UI (planned)

Inspired by OpenClaw's channel registry and Nanobot's simple base class.
"""

from .base import BaseChannel, ChannelConfig, ChannelMessage, MediaAttachment
from .manager import ChannelManager
from .telegram import TelegramChannel, TelegramConfig
from .whatsapp import WhatsAppChannel, WhatsAppConfig

__all__ = [
    "BaseChannel",
    "ChannelConfig",
    "ChannelMessage",
    "MediaAttachment",
    "ChannelManager",
    "TelegramChannel",
    "TelegramConfig",
    "WhatsAppChannel",
    "WhatsAppConfig",
]
