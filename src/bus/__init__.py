"""Message bus for decoupled communication between channels and agent."""

from .queue import MessageBus
from .events import InboundMessage, OutboundMessage

__all__ = ["MessageBus", "InboundMessage", "OutboundMessage"]
