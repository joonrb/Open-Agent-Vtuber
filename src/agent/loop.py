"""Core agent loop implementation.

Combines:
- Nanobot's minimal observe → decide → act → store pattern
- LangGraph's explicit state transitions

References:
- references/nanobot/nanobot/agent/loop.py
- references/langgraph/libs/langgraph/langgraph/pregel/_loop.py
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Callable, Awaitable

from bus.events import InboundMessage, OutboundMessage
from bus.queue import MessageBus
from providers.base import (
    LLMProvider,
    LLMResponse,
    Message,
    MessageRole,
    ToolDefinition,
    ToolCall,
)

from .state import (
    AgentState,
    AgentPhase,
    StateManager,
    ToolCallRequest,
    MemoryRef,
)


logger = logging.getLogger(__name__)


# Type alias for tool executor function
ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[str]]


class AgentLoop:
    """Minimal agent loop with explicit state management.

    The loop follows the pattern:
        OBSERVE → DECIDE → ACT → STORE

    With explicit state transitions at each phase.

    Key features:
    - Explicit state object (not hidden in prompts)
    - Tool execution with iteration limits
    - Memory context loading
    - Checkpoint support for persistence
    """

    def __init__(
        self,
        provider: LLMProvider,
        bus: MessageBus,
        tools: list[ToolDefinition] | None = None,
        tool_executor: ToolExecutor | None = None,
        system_prompt: str = "",
        model: str | None = None,
        max_iterations: int = 20,
        temperature: float = 0.7,
        on_checkpoint: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_memory_query: Callable[[str], Awaitable[list[MemoryRef]]] | None = None,
    ):
        """Initialize the agent loop.

        Args:
            provider: LLM provider for chat completion
            bus: Message bus for communication
            tools: Available tools the agent can use
            tool_executor: Function to execute tools
            system_prompt: Base system prompt
            model: Model to use for completion
            max_iterations: Maximum iterations per request
            temperature: Sampling temperature
            on_checkpoint: Callback when checkpoint is created
            on_memory_query: Callback to query memory for context
        """
        self.provider = provider
        self.bus = bus
        self.tools = tools or []
        self.tool_executor = tool_executor
        self.system_prompt = system_prompt
        self.model = model
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.on_checkpoint = on_checkpoint
        self.on_memory_query = on_memory_query

        self._running = False
        self._state_managers: dict[str, StateManager] = {}

    async def start(self) -> None:
        """Start the agent loop."""
        if self._running:
            return

        self._running = True
        logger.info("Agent loop started")

        # Start consuming messages
        asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Stop the agent loop."""
        self._running = False
        logger.info("Agent loop stopped")

    async def _run(self) -> None:
        """Main loop: consume messages and process them."""
        async for message in self.bus.consume_inbound():
            if not self._running:
                break

            try:
                await self._process_message(message)
            except Exception as e:
                logger.exception(f"Error processing message: {e}")
                # Send error response
                await self._send_error_response(message, str(e))

    async def _process_message(self, message: InboundMessage) -> None:
        """Process a single inbound message.

        This is the main entry point that orchestrates the agent loop phases.
        """
        session_id = message.session_id or f"{message.channel}:{message.sender_id}"

        # Get or create state manager for this session
        state_manager = self._get_state_manager(session_id)

        # Phase 1: OBSERVE
        state = await self._observe(state_manager, message)

        # Loop: DECIDE → ACT until terminal or max iterations
        while not state.is_terminal and state.current_iteration_within_limit:
            # Phase 2: DECIDE
            state = await self._decide(state_manager)

            # Check if we got tool calls
            if state.has_pending_tools:
                # Phase 3: ACT
                state = await self._act(state_manager)
            else:
                # No tool calls = final response
                break

            # Checkpoint after each iteration
            await self._checkpoint(state_manager)

        # Check for iteration limit
        if not state.current_iteration_within_limit:
            logger.warning(f"Session {session_id} hit iteration limit")
            state_manager.set_error("Maximum iterations reached")

        # Phase 4: STORE
        await self._store(state_manager, message)

        # Send response
        await self._send_response(state_manager.state, message)

    async def _observe(
        self,
        state_manager: StateManager,
        message: InboundMessage,
    ) -> AgentState:
        """OBSERVE phase: Initialize state from input.

        - Create/restore state
        - Add user message
        - Load relevant memory context
        """
        state_manager.transition_phase(AgentPhase.OBSERVING)
        logger.debug(f"OBSERVE: Processing message for session {state_manager.session_id}")

        # Add user message to conversation
        user_message = Message(
            role=MessageRole.USER,
            content=message.content,
        )
        state_manager.add_message(user_message)

        # Load memory context if callback provided
        if self.on_memory_query:
            try:
                memory_refs = await self.on_memory_query(message.content)
                for ref in memory_refs:
                    state_manager.add_memory_ref(ref)
                logger.debug(f"Loaded {len(memory_refs)} memory references")
            except Exception as e:
                logger.warning(f"Memory query failed: {e}")

        return state_manager.state

    async def _decide(self, state_manager: StateManager) -> AgentState:
        """DECIDE phase: Call LLM to determine next action.

        - Build messages with context
        - Call LLM with tools
        - Parse response for content or tool calls
        """
        state_manager.transition_phase(AgentPhase.DECIDING)
        state_manager.increment_iteration()
        logger.debug(f"DECIDE: Iteration {state_manager.state.iteration}")

        # Build messages for LLM
        messages = self._build_messages(state_manager.state)

        # Call LLM
        try:
            response = await self.provider.chat(
                messages=messages,
                model=self.model,
                tools=self.tools if self.tools else None,
                temperature=self.temperature,
            )

            # Handle response
            if response.has_tool_calls:
                # Set pending tool calls
                state_manager.set_pending_tools(response.tool_calls)

                # Add assistant message with tool calls
                assistant_message = Message(
                    role=MessageRole.ASSISTANT,
                    content=response.content or "",
                    tool_calls=response.tool_calls,
                )
                state_manager.add_message(assistant_message)

            else:
                # Final response - add to messages
                if response.content:
                    assistant_message = Message(
                        role=MessageRole.ASSISTANT,
                        content=response.content,
                    )
                    state_manager.add_message(assistant_message)

                # Mark as complete
                state_manager.transition_phase(AgentPhase.COMPLETE)

        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            state_manager.set_error(f"LLM call failed: {e}")

        return state_manager.state

    async def _act(self, state_manager: StateManager) -> AgentState:
        """ACT phase: Execute pending tool calls.

        - Execute each tool in sequence
        - Add tool results to messages
        - Clear pending tools
        """
        state_manager.transition_phase(AgentPhase.ACTING)
        logger.debug(f"ACT: Executing {len(state_manager.state.pending_tool_calls)} tools")

        if not self.tool_executor:
            logger.warning("No tool executor configured, skipping tool execution")
            # Clear pending tools and continue
            state_manager.state.pending_tool_calls = []
            return state_manager.state

        # Execute each pending tool
        for tool_request in list(state_manager.state.pending_tool_calls):
            try:
                # Execute the tool
                result = await self.tool_executor(
                    tool_request.name,
                    tool_request.arguments,
                )

                # Mark as completed
                state_manager.complete_tool_call(
                    tool_request.id,
                    result=result,
                )

                # Add tool result message
                tool_message = Message(
                    role=MessageRole.TOOL,
                    content=result,
                    name=tool_request.name,
                    tool_call_id=tool_request.id,
                )
                state_manager.add_message(tool_message)

                logger.debug(f"Tool {tool_request.name} completed")

            except Exception as e:
                logger.error(f"Tool {tool_request.name} failed: {e}")

                # Mark as failed
                state_manager.complete_tool_call(
                    tool_request.id,
                    error=str(e),
                )

                # Add error as tool result
                tool_message = Message(
                    role=MessageRole.TOOL,
                    content=f"Error: {e}",
                    name=tool_request.name,
                    tool_call_id=tool_request.id,
                )
                state_manager.add_message(tool_message)

        return state_manager.state

    async def _store(
        self,
        state_manager: StateManager,
        original_message: InboundMessage,
    ) -> None:
        """STORE phase: Persist state and memory updates.

        - Create final checkpoint
        - Trigger any memory consolidation
        """
        state_manager.transition_phase(AgentPhase.STORING)
        logger.debug("STORE: Persisting state")

        # Create checkpoint
        await self._checkpoint(state_manager)

    async def _checkpoint(self, state_manager: StateManager) -> None:
        """Create and optionally persist a checkpoint."""
        checkpoint = state_manager.create_checkpoint()

        if self.on_checkpoint:
            try:
                await self.on_checkpoint(checkpoint)
            except Exception as e:
                logger.warning(f"Checkpoint callback failed: {e}")

    def _build_messages(self, state: AgentState) -> list[Message]:
        """Build the message list for LLM call.

        Includes:
        - System prompt with memory context
        - Conversation history
        """
        messages = []

        # Build system prompt with memory context
        system_content = self._build_system_prompt(state)
        if system_content:
            messages.append(Message(
                role=MessageRole.SYSTEM,
                content=system_content,
            ))

        # Add conversation history
        messages.extend(state.messages)

        return messages

    def _build_system_prompt(self, state: AgentState) -> str:
        """Build system prompt with memory context."""
        parts = []

        # Base system prompt
        if state.system_prompt:
            parts.append(state.system_prompt)
        elif self.system_prompt:
            parts.append(self.system_prompt)

        # Add memory context if available
        if state.memory_refs:
            parts.append("\n## Relevant Context")
            for ref in state.memory_refs:
                parts.append(f"\n### {ref.collection}/{ref.key}")
                parts.append(ref.content)

        return "\n\n".join(parts)

    def _get_state_manager(self, session_id: str) -> StateManager:
        """Get or create a state manager for a session."""
        if session_id not in self._state_managers:
            state_manager = StateManager(
                session_id=session_id,
                max_iterations=self.max_iterations,
            )
            state_manager.initialize(system_prompt=self.system_prompt)
            self._state_managers[session_id] = state_manager

        return self._state_managers[session_id]

    async def _send_response(
        self,
        state: AgentState,
        original_message: InboundMessage,
    ) -> None:
        """Send the agent's response back through the bus."""
        # Get the last assistant message
        response_content = ""
        for msg in reversed(state.messages):
            if msg.role == MessageRole.ASSISTANT and msg.content:
                response_content = msg.content
                break

        if not response_content:
            response_content = "I apologize, but I couldn't generate a response."

        outbound = OutboundMessage(
            channel=original_message.channel,
            recipient_id=original_message.sender_id,
            content=response_content,
            session_id=state.session_id,
            is_error=state.phase == AgentPhase.ERROR,
        )

        await self.bus.publish_outbound(outbound)

    async def _send_error_response(
        self,
        original_message: InboundMessage,
        error: str,
    ) -> None:
        """Send an error response."""
        outbound = OutboundMessage(
            channel=original_message.channel,
            recipient_id=original_message.sender_id,
            content=f"An error occurred: {error}",
            session_id=original_message.session_id or f"{original_message.channel}:{original_message.sender_id}",
            is_error=True,
        )

        await self.bus.publish_outbound(outbound)

    # --- Session Management ---

    def get_session_state(self, session_id: str) -> AgentState | None:
        """Get the current state for a session."""
        manager = self._state_managers.get(session_id)
        return manager.state if manager else None

    def clear_session(self, session_id: str) -> None:
        """Clear a session's state."""
        if session_id in self._state_managers:
            del self._state_managers[session_id]

    def list_sessions(self) -> list[str]:
        """List all active session IDs."""
        return list(self._state_managers.keys())


class AgentLoopBuilder:
    """Builder pattern for creating AgentLoop instances."""

    def __init__(self):
        self._provider: LLMProvider | None = None
        self._bus: MessageBus | None = None
        self._tools: list[ToolDefinition] = []
        self._tool_executor: ToolExecutor | None = None
        self._system_prompt: str = ""
        self._model: str | None = None
        self._max_iterations: int = 20
        self._temperature: float = 0.7
        self._on_checkpoint: Callable[[dict[str, Any]], Awaitable[None]] | None = None
        self._on_memory_query: Callable[[str], Awaitable[list[MemoryRef]]] | None = None

    def with_provider(self, provider: LLMProvider) -> "AgentLoopBuilder":
        """Set the LLM provider."""
        self._provider = provider
        return self

    def with_bus(self, bus: MessageBus) -> "AgentLoopBuilder":
        """Set the message bus."""
        self._bus = bus
        return self

    def with_tools(self, tools: list[ToolDefinition]) -> "AgentLoopBuilder":
        """Set available tools."""
        self._tools = tools
        return self

    def with_tool_executor(self, executor: ToolExecutor) -> "AgentLoopBuilder":
        """Set the tool executor."""
        self._tool_executor = executor
        return self

    def with_system_prompt(self, prompt: str) -> "AgentLoopBuilder":
        """Set the system prompt."""
        self._system_prompt = prompt
        return self

    def with_model(self, model: str) -> "AgentLoopBuilder":
        """Set the model."""
        self._model = model
        return self

    def with_max_iterations(self, max_iter: int) -> "AgentLoopBuilder":
        """Set maximum iterations."""
        self._max_iterations = max_iter
        return self

    def with_temperature(self, temp: float) -> "AgentLoopBuilder":
        """Set temperature."""
        self._temperature = temp
        return self

    def with_checkpoint_callback(
        self,
        callback: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> "AgentLoopBuilder":
        """Set checkpoint callback."""
        self._on_checkpoint = callback
        return self

    def with_memory_query(
        self,
        callback: Callable[[str], Awaitable[list[MemoryRef]]],
    ) -> "AgentLoopBuilder":
        """Set memory query callback."""
        self._on_memory_query = callback
        return self

    def build(self) -> AgentLoop:
        """Build the AgentLoop instance."""
        if not self._provider:
            raise ValueError("Provider is required")
        if not self._bus:
            raise ValueError("Message bus is required")

        return AgentLoop(
            provider=self._provider,
            bus=self._bus,
            tools=self._tools,
            tool_executor=self._tool_executor,
            system_prompt=self._system_prompt,
            model=self._model,
            max_iterations=self._max_iterations,
            temperature=self._temperature,
            on_checkpoint=self._on_checkpoint,
            on_memory_query=self._on_memory_query,
        )
