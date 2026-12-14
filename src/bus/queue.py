"""Async message bus for agent communication.

Inspired by Nanobot's simple queue-based message bus.
Reference: references/nanobot/nanobot/bus/queue.py

The bus decouples channels from the agent loop:
- Channels publish inbound messages
- Agent consumes inbound, publishes outbound
- Channels subscribe to outbound for their channel
"""

import asyncio
from collections.abc import AsyncIterator
from typing import Callable, Awaitable

from .events import InboundMessage, OutboundMessage, SystemEvent


class MessageBus:
    """Async message bus for decoupled agent communication.

    Provides two async queues:
    - inbound: Messages from channels to agent
    - outbound: Messages from agent to channels

    Plus subscription mechanism for targeted delivery.
    """

    def __init__(self, max_queue_size: int = 100):
        self._inbound: asyncio.Queue[InboundMessage] = asyncio.Queue(maxsize=max_queue_size)
        self._outbound: asyncio.Queue[OutboundMessage] = asyncio.Queue(maxsize=max_queue_size)
        self._system: asyncio.Queue[SystemEvent] = asyncio.Queue(maxsize=max_queue_size)

        # Outbound subscribers by channel name
        self._subscribers: dict[str, list[Callable[[OutboundMessage], Awaitable[None]]]] = {}

        # Running state
        self._running = False
        self._dispatch_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Start the message bus dispatcher."""
        if self._running:
            return

        self._running = True
        self._dispatch_task = asyncio.create_task(self._dispatch_outbound())

    async def stop(self) -> None:
        """Stop the message bus."""
        self._running = False

        if self._dispatch_task:
            self._dispatch_task.cancel()
            try:
                await self._dispatch_task
            except asyncio.CancelledError:
                pass
            self._dispatch_task = None

    # --- Inbound (Channel → Agent) ---

    async def publish_inbound(self, message: InboundMessage) -> None:
        """Publish a message from a channel to the agent."""
        await self._inbound.put(message)

    async def consume_inbound(self) -> AsyncIterator[InboundMessage]:
        """Consume inbound messages (used by agent loop)."""
        while self._running:
            try:
                message = await asyncio.wait_for(self._inbound.get(), timeout=1.0)
                yield message
                self._inbound.task_done()
            except asyncio.TimeoutError:
                continue

    def inbound_nowait(self) -> InboundMessage | None:
        """Non-blocking inbound get (returns None if empty)."""
        try:
            return self._inbound.get_nowait()
        except asyncio.QueueEmpty:
            return None

    # --- Outbound (Agent → Channel) ---

    async def publish_outbound(self, message: OutboundMessage) -> None:
        """Publish a message from agent to channels."""
        await self._outbound.put(message)

    def subscribe(
        self,
        channel: str,
        handler: Callable[[OutboundMessage], Awaitable[None]]
    ) -> None:
        """Subscribe a handler to outbound messages for a specific channel."""
        if channel not in self._subscribers:
            self._subscribers[channel] = []
        self._subscribers[channel].append(handler)

    def unsubscribe(
        self,
        channel: str,
        handler: Callable[[OutboundMessage], Awaitable[None]]
    ) -> None:
        """Unsubscribe a handler from a channel."""
        if channel in self._subscribers:
            self._subscribers[channel] = [
                h for h in self._subscribers[channel] if h != handler
            ]

    async def _dispatch_outbound(self) -> None:
        """Background task to dispatch outbound messages to subscribers."""
        while self._running:
            try:
                message = await asyncio.wait_for(self._outbound.get(), timeout=1.0)

                # Dispatch to channel-specific subscribers
                handlers = self._subscribers.get(message.channel, [])
                if handlers:
                    await asyncio.gather(
                        *[handler(message) for handler in handlers],
                        return_exceptions=True
                    )

                self._outbound.task_done()

            except asyncio.TimeoutError:
                continue

    # --- System Events ---

    async def publish_system(self, event: SystemEvent) -> None:
        """Publish a system event."""
        await self._system.put(event)

    async def consume_system(self) -> AsyncIterator[SystemEvent]:
        """Consume system events."""
        while self._running:
            try:
                event = await asyncio.wait_for(self._system.get(), timeout=1.0)
                yield event
                self._system.task_done()
            except asyncio.TimeoutError:
                continue

    # --- Utilities ---

    @property
    def inbound_size(self) -> int:
        """Current inbound queue size."""
        return self._inbound.qsize()

    @property
    def outbound_size(self) -> int:
        """Current outbound queue size."""
        return self._outbound.qsize()

    @property
    def is_running(self) -> bool:
        """Whether the bus is running."""
        return self._running
