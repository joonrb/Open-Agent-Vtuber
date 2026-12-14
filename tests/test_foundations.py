"""Tests for foundation components.

Tests the core modules:
- Message bus
- State management
- Checkpoint system
- Memory store
"""

import asyncio
import pytest
import tempfile
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bus.events import InboundMessage, OutboundMessage
from bus.queue import MessageBus
from agent.state import AgentState, AgentPhase, StateManager, StateChannel
from agent.checkpoint import InMemoryCheckpointSaver, SQLiteCheckpointSaver, SessionStore
from memory.store import MemoryRecord
from memory.sqlite_store import SQLiteMemoryStore
from providers.base import Message, MessageRole, ToolCall, ToolDefinition


class TestMessageBus:
    """Tests for MessageBus."""

    @pytest.mark.asyncio
    async def test_inbound_publish_consume(self):
        """Test basic inbound message flow."""
        bus = MessageBus()
        await bus.start()

        # Publish a message
        msg = InboundMessage(
            channel="test",
            sender_id="user1",
            content="Hello",
        )
        await bus.publish_inbound(msg)

        # Consume it
        received = bus.inbound_nowait()
        assert received is not None
        assert received.content == "Hello"
        assert received.sender_id == "user1"

        await bus.stop()

    @pytest.mark.asyncio
    async def test_outbound_subscription(self):
        """Test outbound message subscription."""
        bus = MessageBus()
        await bus.start()

        received_messages = []

        async def handler(msg: OutboundMessage):
            received_messages.append(msg)

        bus.subscribe("test_channel", handler)

        # Publish outbound
        msg = OutboundMessage(
            channel="test_channel",
            recipient_id="user1",
            content="Response",
            session_id="test:user1",
        )
        await bus.publish_outbound(msg)

        # Wait for dispatch
        await asyncio.sleep(0.1)

        assert len(received_messages) == 1
        assert received_messages[0].content == "Response"

        await bus.stop()


class TestAgentState:
    """Tests for AgentState and StateManager."""

    def test_state_initialization(self):
        """Test state manager initialization."""
        manager = StateManager(session_id="test_session")
        state = manager.initialize(system_prompt="Test prompt")

        assert state.session_id == "test_session"
        assert state.system_prompt == "Test prompt"
        assert state.phase == AgentPhase.IDLE
        assert state.iteration == 0

    def test_phase_transitions(self):
        """Test phase transitions."""
        manager = StateManager(session_id="test")
        manager.initialize()

        manager.transition_phase(AgentPhase.OBSERVING)
        assert manager.state.phase == AgentPhase.OBSERVING

        manager.transition_phase(AgentPhase.DECIDING)
        assert manager.state.phase == AgentPhase.DECIDING

    def test_message_tracking(self):
        """Test message addition."""
        manager = StateManager(session_id="test")
        manager.initialize()

        msg = Message(role=MessageRole.USER, content="Hello")
        manager.add_message(msg)

        assert len(manager.state.messages) == 1
        assert manager.state.messages[0].content == "Hello"

    def test_checkpoint_creation(self):
        """Test checkpoint creation."""
        manager = StateManager(session_id="test")
        manager.initialize(system_prompt="Test")

        msg = Message(role=MessageRole.USER, content="Hello")
        manager.add_message(msg)

        checkpoint = manager.create_checkpoint()

        assert "state" in checkpoint
        assert checkpoint["state"]["session_id"] == "test"
        assert len(checkpoint["state"]["messages"]) == 1


class TestStateChannel:
    """Tests for StateChannel."""

    def test_basic_update(self):
        """Test basic channel update."""
        channel = StateChannel(default="initial")
        assert channel.get() == "initial"
        assert channel.version == 0

        channel.update("updated")
        assert channel.get() == "updated"
        assert channel.version == 1

    def test_reducer(self):
        """Test channel with reducer."""
        def list_reducer(old: list, new: list) -> list:
            return old + new

        channel = StateChannel(default=[], reducer=list_reducer)
        channel.update([1, 2])
        channel.update([3, 4])

        assert channel.get() == [1, 2, 3, 4]

    def test_checkpoint_restore(self):
        """Test checkpoint and restore."""
        channel = StateChannel(default=0)
        channel.update(42)

        checkpoint = channel.checkpoint()

        new_channel = StateChannel()
        new_channel.restore(checkpoint)

        assert new_channel.get() == 42
        assert new_channel.version == 1


class TestCheckpointSaver:
    """Tests for checkpoint savers."""

    @pytest.mark.asyncio
    async def test_memory_saver(self):
        """Test in-memory checkpoint saver."""
        saver = InMemoryCheckpointSaver()

        # Store a checkpoint
        await saver.put(
            session_id="test",
            checkpoint_id="cp1",
            data={"messages": ["hello"]},
            metadata={"version": 1},
        )

        # Retrieve it
        checkpoint = await saver.get("test", "cp1")
        assert checkpoint is not None
        assert checkpoint.data["messages"] == ["hello"]

        # Get latest
        latest = await saver.get("test")
        assert latest is not None
        assert latest.metadata.checkpoint_id == "cp1"

    @pytest.mark.asyncio
    async def test_sqlite_saver(self):
        """Test SQLite checkpoint saver."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "checkpoints.db"
            saver = SQLiteCheckpointSaver(db_path)

            # Store checkpoints
            await saver.put(
                session_id="test",
                checkpoint_id="cp1",
                data={"iteration": 1},
                metadata={"version": 1, "phase": "deciding"},
            )

            await saver.put(
                session_id="test",
                checkpoint_id="cp2",
                data={"iteration": 2},
                metadata={"version": 2, "phase": "acting"},
            )

            # Get specific
            cp1 = await saver.get("test", "cp1")
            assert cp1 is not None
            assert cp1.data["iteration"] == 1

            # Get latest
            latest = await saver.get("test")
            assert latest is not None
            assert latest.data["iteration"] == 2

            # List checkpoints
            checkpoints = []
            async for meta in saver.list("test"):
                checkpoints.append(meta)

            assert len(checkpoints) == 2


class TestSessionStore:
    """Tests for SessionStore."""

    @pytest.mark.asyncio
    async def test_append_and_load(self):
        """Test session append and load."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SessionStore(tmpdir)

            # Append entries
            await store.append("test_session", {"type": "message", "content": "hello"})
            await store.append("test_session", {"type": "message", "content": "world"})

            # Load entries
            entries = await store.load("test_session")

            assert len(entries) == 2
            assert entries[0]["content"] == "hello"
            assert entries[1]["content"] == "world"

    @pytest.mark.asyncio
    async def test_list_sessions(self):
        """Test listing sessions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SessionStore(tmpdir)

            await store.append("session1", {"data": 1})
            await store.append("session2", {"data": 2})

            sessions = await store.list_sessions()

            assert len(sessions) == 2
            assert "session1" in sessions or "session1".replace(":", "_") in str(sessions)


class TestMemoryStore:
    """Tests for SQLiteMemoryStore."""

    @pytest.mark.asyncio
    async def test_save_and_get(self):
        """Test basic save and get."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "memory.db"
            store = SQLiteMemoryStore(str(db_path))

            # Save a record
            record = await store.save(
                collection="facts",
                key="user_name",
                content="The user's name is Alice",
                metadata={"source": "conversation"},
            )

            assert record.id == "facts:user_name"
            assert record.content == "The user's name is Alice"

            # Get it back
            retrieved = await store.get("facts", "user_name")
            assert retrieved is not None
            assert retrieved.content == record.content

    @pytest.mark.asyncio
    async def test_search(self):
        """Test full-text search."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "memory.db"
            store = SQLiteMemoryStore(str(db_path))

            # Save some records
            await store.save("facts", "name", "The user's name is Alice")
            await store.save("facts", "job", "Alice works as a software engineer")
            await store.save("facts", "hobby", "Bob likes playing chess")

            # Search
            results = await store.search("Alice", collections=["facts"])

            assert len(results) >= 1
            assert any("Alice" in r.record.content for r in results)

    @pytest.mark.asyncio
    async def test_collections(self):
        """Test collection operations."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "memory.db"
            store = SQLiteMemoryStore(str(db_path))

            # Create collections implicitly via save
            await store.save("collection1", "key1", "content1")
            await store.save("collection2", "key1", "content2")

            collections = await store.list_collections()

            assert "collection1" in collections
            assert "collection2" in collections

            # Delete collection
            await store.delete_collection("collection1")
            collections = await store.list_collections()

            assert "collection1" not in collections
            assert "collection2" in collections


class TestProviderTypes:
    """Tests for provider type definitions."""

    def test_message_creation(self):
        """Test Message dataclass."""
        msg = Message(
            role=MessageRole.USER,
            content="Hello",
        )
        assert msg.role == MessageRole.USER
        assert msg.content == "Hello"

    def test_tool_call(self):
        """Test ToolCall dataclass."""
        tc = ToolCall(
            id="call_123",
            name="search",
            arguments={"query": "test"},
        )
        assert tc.name == "search"
        assert tc.arguments["query"] == "test"

    def test_tool_definition(self):
        """Test ToolDefinition to OpenAI format."""
        tool = ToolDefinition(
            name="get_weather",
            description="Get current weather",
            parameters={
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
                "required": ["location"],
            },
        )

        openai_format = tool.to_openai_format()

        assert openai_format["type"] == "function"
        assert openai_format["function"]["name"] == "get_weather"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
