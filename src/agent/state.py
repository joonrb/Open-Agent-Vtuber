"""Agent state management.

Inspired by LangGraph's explicit state model with channels.
References:
- references/langgraph/libs/langgraph/langgraph/graph/state.py
- references/langgraph/libs/langgraph/langgraph/channels/base.py

Key concepts:
- AgentState: Typed state object with versioning
- StateChannel: Single-value container with change tracking
- StateManager: Coordinates state updates and checkpointing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Generic, TypeVar, Callable
import copy
import uuid

from providers.base import Message, ToolCall


T = TypeVar("T")


class AgentPhase(str, Enum):
    """Current phase in the agent loop."""

    IDLE = "idle"
    OBSERVING = "observing"
    DECIDING = "deciding"
    ACTING = "acting"
    STORING = "storing"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class ToolCallRequest:
    """A pending tool call to execute."""

    id: str
    name: str
    arguments: dict[str, Any]
    status: str = "pending"  # pending, executing, completed, failed
    result: str | None = None
    error: str | None = None


@dataclass
class MemoryRef:
    """Reference to a loaded memory item."""

    collection: str
    key: str
    content: str
    relevance: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentState:
    """Explicit state object for the agent loop.

    Combines ideas from:
    - LangGraph's typed state schema
    - Nanobot's simple message tracking

    All state changes should go through StateManager to ensure
    proper versioning and checkpointing.
    """

    # Unique identifiers
    session_id: str
    checkpoint_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # Conversation state
    messages: list[Message] = field(default_factory=list)
    system_prompt: str = ""

    # Current execution phase
    phase: AgentPhase = AgentPhase.IDLE
    iteration: int = 0
    max_iterations: int = 20

    # Tool execution state
    pending_tool_calls: list[ToolCallRequest] = field(default_factory=list)
    completed_tool_calls: list[ToolCallRequest] = field(default_factory=list)

    # Memory context
    memory_refs: list[MemoryRef] = field(default_factory=list)
    working_memory: dict[str, Any] = field(default_factory=dict)

    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    version: int = 0

    # Error tracking
    last_error: str | None = None

    def copy(self) -> "AgentState":
        """Create a deep copy of the state."""
        return copy.deepcopy(self)

    @property
    def is_terminal(self) -> bool:
        """Whether the agent has reached a terminal state."""
        return self.phase in (AgentPhase.COMPLETE, AgentPhase.ERROR)

    @property
    def has_pending_tools(self) -> bool:
        """Whether there are pending tool calls."""
        return len(self.pending_tool_calls) > 0

    @property
    def current_iteration_within_limit(self) -> bool:
        """Whether we're within the iteration limit."""
        return self.iteration < self.max_iterations


class StateChannel(Generic[T]):
    """A single-value channel with versioning.

    Inspired by LangGraph's LastValue channel.
    Reference: references/langgraph/libs/langgraph/langgraph/channels/last_value.py

    Provides:
    - Single value storage
    - Version tracking for change detection
    - Optional reducer for combining updates
    """

    def __init__(
        self,
        default: T | None = None,
        reducer: Callable[[T, T], T] | None = None,
    ):
        """Initialize the channel.

        Args:
            default: Default value
            reducer: Optional function to combine old and new values
        """
        self._value: T | None = default
        self._version: int = 0
        self._reducer = reducer
        self._updated_at: datetime | None = None

    def get(self) -> T | None:
        """Get the current value."""
        return self._value

    def update(self, value: T) -> None:
        """Update the channel value."""
        if self._reducer and self._value is not None:
            self._value = self._reducer(self._value, value)
        else:
            self._value = value

        self._version += 1
        self._updated_at = datetime.now()

    def clear(self) -> None:
        """Clear the channel value."""
        self._value = None
        self._version += 1
        self._updated_at = datetime.now()

    @property
    def version(self) -> int:
        """Current version number."""
        return self._version

    @property
    def updated_at(self) -> datetime | None:
        """When the channel was last updated."""
        return self._updated_at

    def checkpoint(self) -> dict[str, Any]:
        """Create a checkpoint of the channel state."""
        return {
            "value": self._value,
            "version": self._version,
            "updated_at": self._updated_at.isoformat() if self._updated_at else None,
        }

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore from a checkpoint."""
        self._value = checkpoint.get("value")
        self._version = checkpoint.get("version", 0)
        updated_at = checkpoint.get("updated_at")
        self._updated_at = datetime.fromisoformat(updated_at) if updated_at else None


def add_messages(existing: list[Message], new: list[Message] | Message) -> list[Message]:
    """Reducer function for message lists.

    Inspired by LangGraph's add_messages reducer.
    Reference: references/langgraph/libs/langgraph/langgraph/graph/message.py
    """
    if isinstance(new, Message):
        new = [new]

    result = list(existing)
    result.extend(new)
    return result


class StateManager:
    """Manages agent state and coordinates updates.

    Provides:
    - State initialization
    - Atomic state transitions
    - Version tracking
    - Checkpoint creation
    """

    def __init__(self, session_id: str, max_iterations: int = 20):
        """Initialize the state manager.

        Args:
            session_id: Unique session identifier
            max_iterations: Maximum agent loop iterations
        """
        self.session_id = session_id
        self.max_iterations = max_iterations

        # Channels for tracking individual state components
        self._channels: dict[str, StateChannel] = {
            "messages": StateChannel(default=[], reducer=add_messages),
            "phase": StateChannel(default=AgentPhase.IDLE),
            "pending_tools": StateChannel(default=[]),
            "memory_refs": StateChannel(default=[]),
            "working_memory": StateChannel(default={}),
        }

        self._state: AgentState | None = None
        self._version_history: list[int] = []

    def initialize(self, system_prompt: str = "") -> AgentState:
        """Create a new initial state."""
        self._state = AgentState(
            session_id=self.session_id,
            system_prompt=system_prompt,
            max_iterations=self.max_iterations,
        )
        self._sync_channels_from_state()
        return self._state

    def restore(self, state: AgentState) -> AgentState:
        """Restore state from a checkpoint."""
        self._state = state
        self._sync_channels_from_state()
        return self._state

    @property
    def state(self) -> AgentState:
        """Get the current state."""
        if self._state is None:
            raise RuntimeError("State not initialized. Call initialize() first.")
        return self._state

    def transition_phase(self, new_phase: AgentPhase) -> None:
        """Transition to a new phase."""
        self.state.phase = new_phase
        self.state.updated_at = datetime.now()
        self._bump_version()
        self._channels["phase"].update(new_phase)

    def add_message(self, message: Message) -> None:
        """Add a message to the conversation."""
        self.state.messages.append(message)
        self.state.updated_at = datetime.now()
        self._bump_version()
        self._channels["messages"].update(message)

    def add_messages(self, messages: list[Message]) -> None:
        """Add multiple messages."""
        for msg in messages:
            self.add_message(msg)

    def set_pending_tools(self, tool_calls: list[ToolCall]) -> None:
        """Set pending tool calls from LLM response."""
        self.state.pending_tool_calls = [
            ToolCallRequest(
                id=tc.id,
                name=tc.name,
                arguments=tc.arguments,
            )
            for tc in tool_calls
        ]
        self._bump_version()
        self._channels["pending_tools"].update(self.state.pending_tool_calls)

    def complete_tool_call(
        self,
        tool_id: str,
        result: str | None = None,
        error: str | None = None,
    ) -> ToolCallRequest | None:
        """Mark a tool call as completed."""
        for tc in self.state.pending_tool_calls:
            if tc.id == tool_id:
                tc.status = "completed" if error is None else "failed"
                tc.result = result
                tc.error = error

                # Move to completed
                self.state.pending_tool_calls.remove(tc)
                self.state.completed_tool_calls.append(tc)
                self._bump_version()
                return tc

        return None

    def add_memory_ref(self, ref: MemoryRef) -> None:
        """Add a memory reference to context."""
        self.state.memory_refs.append(ref)
        self._bump_version()
        self._channels["memory_refs"].update(ref)

    def set_working_memory(self, key: str, value: Any) -> None:
        """Set a value in working memory."""
        self.state.working_memory[key] = value
        self._bump_version()

    def increment_iteration(self) -> None:
        """Increment the iteration counter."""
        self.state.iteration += 1
        self._bump_version()

    def set_error(self, error: str) -> None:
        """Set an error and transition to error phase."""
        self.state.last_error = error
        self.transition_phase(AgentPhase.ERROR)

    def create_checkpoint(self) -> dict[str, Any]:
        """Create a checkpoint of the current state."""
        return {
            "state": {
                "session_id": self.state.session_id,
                "checkpoint_id": self.state.checkpoint_id,
                "messages": [self._message_to_dict(m) for m in self.state.messages],
                "system_prompt": self.state.system_prompt,
                "phase": self.state.phase.value,
                "iteration": self.state.iteration,
                "max_iterations": self.state.max_iterations,
                "pending_tool_calls": [self._tool_request_to_dict(t) for t in self.state.pending_tool_calls],
                "completed_tool_calls": [self._tool_request_to_dict(t) for t in self.state.completed_tool_calls],
                "memory_refs": [self._memory_ref_to_dict(m) for m in self.state.memory_refs],
                "working_memory": self.state.working_memory,
                "created_at": self.state.created_at.isoformat(),
                "updated_at": self.state.updated_at.isoformat(),
                "version": self.state.version,
                "last_error": self.state.last_error,
            },
            "channels": {
                name: channel.checkpoint()
                for name, channel in self._channels.items()
            },
            "version_history": self._version_history.copy(),
        }

    def _bump_version(self) -> None:
        """Increment the state version."""
        self.state.version += 1
        self.state.updated_at = datetime.now()
        self._version_history.append(self.state.version)

    def _sync_channels_from_state(self) -> None:
        """Sync channel values from state."""
        self._channels["messages"].update(self.state.messages)
        self._channels["phase"].update(self.state.phase)
        self._channels["pending_tools"].update(self.state.pending_tool_calls)
        self._channels["memory_refs"].update(self.state.memory_refs)
        self._channels["working_memory"].update(self.state.working_memory)

    def _message_to_dict(self, msg: Message) -> dict[str, Any]:
        """Convert a Message to dict for serialization."""
        d: dict[str, Any] = {
            "role": msg.role.value,
            "content": msg.content,
        }
        if msg.name:
            d["name"] = msg.name
        if msg.tool_call_id:
            d["tool_call_id"] = msg.tool_call_id
        if msg.tool_calls:
            d["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in msg.tool_calls
            ]
        return d

    def _tool_request_to_dict(self, req: ToolCallRequest) -> dict[str, Any]:
        """Convert a ToolCallRequest to dict."""
        return {
            "id": req.id,
            "name": req.name,
            "arguments": req.arguments,
            "status": req.status,
            "result": req.result,
            "error": req.error,
        }

    def _memory_ref_to_dict(self, ref: MemoryRef) -> dict[str, Any]:
        """Convert a MemoryRef to dict."""
        return {
            "collection": ref.collection,
            "key": ref.key,
            "content": ref.content,
            "relevance": ref.relevance,
            "metadata": ref.metadata,
        }
