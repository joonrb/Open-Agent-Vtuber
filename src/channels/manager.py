"""Channel manager for coordinating multiple messaging platforms.

Inspired by OpenClaw's channel registry pattern.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Awaitable

from bus import MessageBus, OutboundMessage
from .base import BaseChannel, ChannelMessage, ChannelStatus


class ChannelManager:
    """Manages multiple channel adapters.

    Provides:
    - Registration and lifecycle management
    - Routing outbound messages to correct channels
    - Unified message handling callback
    - Health monitoring
    """

    def __init__(
        self,
        bus: MessageBus,
        on_message: Callable[[ChannelMessage], Awaitable[str | None]] | None = None,
    ):
        """Initialize channel manager.

        Args:
            bus: Message bus for communication
            on_message: Global message handler callback
        """
        self.bus = bus
        self.on_message = on_message
        self._channels: dict[str, BaseChannel] = {}
        self._running = False

    @property
    def channels(self) -> dict[str, BaseChannel]:
        """Get all registered channels."""
        return self._channels.copy()

    def register(self, channel: BaseChannel) -> None:
        """Register a channel adapter.

        Args:
            channel: Channel to register
        """
        if channel.name in self._channels:
            raise ValueError(f"Channel '{channel.name}' already registered")

        self._channels[channel.name] = channel

    def unregister(self, name: str) -> bool:
        """Unregister a channel by name.

        Args:
            name: Channel name

        Returns:
            True if removed, False if not found
        """
        if name in self._channels:
            del self._channels[name]
            return True
        return False

    def get(self, name: str) -> BaseChannel | None:
        """Get a channel by name.

        Args:
            name: Channel name

        Returns:
            Channel if found, None otherwise
        """
        return self._channels.get(name)

    async def start_all(self) -> dict[str, bool]:
        """Start all enabled channels.

        Returns:
            Dict of channel_name -> success status
        """
        self._running = True
        results = {}

        # Subscribe to outbound messages
        self.bus.subscribe_outbound(self._handle_outbound)

        # Start channels concurrently
        async def start_channel(name: str, channel: BaseChannel) -> tuple[str, bool]:
            if not channel.config.enabled:
                return (name, False)
            try:
                await channel.start()
                return (name, True)
            except Exception as e:
                print(f"Failed to start channel '{name}': {e}")
                return (name, False)

        tasks = [
            start_channel(name, channel)
            for name, channel in self._channels.items()
        ]

        for coro in asyncio.as_completed(tasks):
            name, success = await coro
            results[name] = success

        return results

    async def stop_all(self) -> None:
        """Stop all channels gracefully."""
        self._running = False

        # Stop channels concurrently
        async def stop_channel(name: str, channel: BaseChannel) -> None:
            try:
                await channel.stop()
            except Exception as e:
                print(f"Error stopping channel '{name}': {e}")

        await asyncio.gather(*[
            stop_channel(name, channel)
            for name, channel in self._channels.items()
            if channel.is_connected
        ])

    async def _handle_outbound(self, message: OutboundMessage) -> None:
        """Handle outbound message from bus.

        Routes to the appropriate channel based on message.channel field.
        """
        channel = self._channels.get(message.channel)
        if channel and channel.is_connected:
            await channel.send_outbound(message)

    async def send(
        self,
        channel_name: str,
        recipient_id: str,
        content: str,
        **kwargs: Any,
    ) -> bool:
        """Send a message through a specific channel.

        Args:
            channel_name: Target channel
            recipient_id: Target user/chat
            content: Message content
            **kwargs: Additional options

        Returns:
            True if sent successfully
        """
        channel = self._channels.get(channel_name)
        if not channel:
            return False
        if not channel.is_connected:
            return False

        return await channel.send(recipient_id, content, **kwargs)

    async def broadcast(
        self,
        content: str,
        recipient_ids: dict[str, str] | None = None,
    ) -> dict[str, bool]:
        """Broadcast a message to all channels.

        Args:
            content: Message content
            recipient_ids: Optional dict of channel_name -> recipient_id
                          If not provided, uses default/last recipient

        Returns:
            Dict of channel_name -> success status
        """
        results = {}

        for name, channel in self._channels.items():
            if not channel.is_connected:
                results[name] = False
                continue

            recipient = recipient_ids.get(name) if recipient_ids else None
            if recipient:
                results[name] = await channel.send(recipient, content)
            else:
                results[name] = False

        return results

    def get_status(self) -> dict[str, Any]:
        """Get status of all channels."""
        return {
            "running": self._running,
            "channels": {
                name: {
                    "status": channel.status.value,
                    "enabled": channel.config.enabled,
                    "stats": channel.get_stats(),
                }
                for name, channel in self._channels.items()
            },
        }

    def get_connected_channels(self) -> list[str]:
        """Get names of all connected channels."""
        return [
            name for name, channel in self._channels.items()
            if channel.status == ChannelStatus.CONNECTED
        ]
