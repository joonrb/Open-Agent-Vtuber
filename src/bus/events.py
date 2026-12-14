"""Message event types for the bus.

Inspired by Nanobot's simple event dataclasses.
Reference: references/nanobot/nanobot/bus/events.py
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class InboundMessage:
    """Message received from a channel (user input)."""

    channel: str
    sender_id: str
    content: str
    session_id: str | None = None
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Optional media attachments
    media_urls: list[str] = field(default_factory=list)
    media_type: str | None = None

    def __post_init__(self):
        # Generate session_id if not provided (channel:sender pattern)
        if self.session_id is None:
            self.session_id = f"{self.channel}:{self.sender_id}"


@dataclass
class OutboundMessage:
    """Message to send back through a channel (agent response)."""

    channel: str
    recipient_id: str
    content: str
    session_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Response type hints
    is_streaming: bool = False
    is_partial: bool = False
    is_error: bool = False

    # Optional attachments
    attachments: list[str] = field(default_factory=list)


@dataclass
class SystemEvent:
    """Internal system events (startup, shutdown, errors)."""

    event_type: str
    timestamp: datetime = field(default_factory=datetime.now)
    data: dict[str, Any] = field(default_factory=dict)
    source: str = "system"
