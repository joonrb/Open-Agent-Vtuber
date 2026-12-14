"""Checkpoint and persistence system.

Inspired by LangGraph's checkpoint architecture.
References:
- references/langgraph/libs/checkpoint/langgraph/checkpoint/base/__init__.py
- references/langgraph/libs/checkpoint/langgraph/checkpoint/memory/__init__.py

Provides:
- Abstract checkpoint saver interface
- SQLite-based implementation for local persistence
- Session history in JSONL format (inspired by Nanobot)
"""

from __future__ import annotations

import json
import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator

import aiosqlite


@dataclass
class CheckpointMetadata:
    """Metadata about a checkpoint."""

    checkpoint_id: str
    session_id: str
    created_at: datetime
    version: int
    phase: str
    iteration: int
    parent_id: str | None = None


@dataclass
class Checkpoint:
    """A complete checkpoint with data and metadata."""

    metadata: CheckpointMetadata
    data: dict[str, Any]


class BaseCheckpointSaver(ABC):
    """Abstract base class for checkpoint persistence.

    Inspired by LangGraph's BaseCheckpointSaver.

    Implementations should support:
    - Storing checkpoints by session_id/checkpoint_id
    - Retrieving latest or specific checkpoints
    - Listing checkpoints for a session
    - Deleting old checkpoints
    """

    @abstractmethod
    async def put(
        self,
        session_id: str,
        checkpoint_id: str,
        data: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store a checkpoint.

        Args:
            session_id: Session identifier
            checkpoint_id: Unique checkpoint identifier
            data: Checkpoint data
            metadata: Optional metadata
        """
        ...

    @abstractmethod
    async def get(
        self,
        session_id: str,
        checkpoint_id: str | None = None,
    ) -> Checkpoint | None:
        """Retrieve a checkpoint.

        Args:
            session_id: Session identifier
            checkpoint_id: Specific checkpoint ID, or None for latest

        Returns:
            Checkpoint if found, None otherwise
        """
        ...

    @abstractmethod
    async def list(
        self,
        session_id: str,
        limit: int = 10,
        before: str | None = None,
    ) -> AsyncIterator[CheckpointMetadata]:
        """List checkpoints for a session.

        Args:
            session_id: Session identifier
            limit: Maximum number to return
            before: Only return checkpoints before this ID

        Yields:
            CheckpointMetadata for each checkpoint
        """
        ...

    @abstractmethod
    async def delete(
        self,
        session_id: str,
        checkpoint_id: str | None = None,
    ) -> None:
        """Delete checkpoint(s).

        Args:
            session_id: Session identifier
            checkpoint_id: Specific ID to delete, or None to delete all
        """
        ...


class InMemoryCheckpointSaver(BaseCheckpointSaver):
    """In-memory checkpoint saver for testing/development.

    Not suitable for production - checkpoints are lost on restart.
    """

    def __init__(self):
        # session_id -> checkpoint_id -> (data, metadata)
        self._storage: dict[str, dict[str, tuple[dict, dict]]] = {}

    async def put(
        self,
        session_id: str,
        checkpoint_id: str,
        data: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if session_id not in self._storage:
            self._storage[session_id] = {}

        meta = metadata or {}
        meta.setdefault("checkpoint_id", checkpoint_id)
        meta.setdefault("session_id", session_id)
        meta.setdefault("created_at", datetime.now().isoformat())

        self._storage[session_id][checkpoint_id] = (data, meta)

    async def get(
        self,
        session_id: str,
        checkpoint_id: str | None = None,
    ) -> Checkpoint | None:
        if session_id not in self._storage:
            return None

        session_checkpoints = self._storage[session_id]

        if checkpoint_id:
            if checkpoint_id not in session_checkpoints:
                return None
            data, meta = session_checkpoints[checkpoint_id]
        else:
            # Get latest (last inserted)
            if not session_checkpoints:
                return None
            checkpoint_id = list(session_checkpoints.keys())[-1]
            data, meta = session_checkpoints[checkpoint_id]

        return Checkpoint(
            metadata=CheckpointMetadata(
                checkpoint_id=meta["checkpoint_id"],
                session_id=meta["session_id"],
                created_at=datetime.fromisoformat(meta["created_at"]),
                version=meta.get("version", 0),
                phase=meta.get("phase", "unknown"),
                iteration=meta.get("iteration", 0),
                parent_id=meta.get("parent_id"),
            ),
            data=data,
        )

    async def list(
        self,
        session_id: str,
        limit: int = 10,
        before: str | None = None,
    ) -> AsyncIterator[CheckpointMetadata]:
        if session_id not in self._storage:
            return

        checkpoints = list(self._storage[session_id].items())

        # Filter by 'before' if specified
        if before:
            checkpoints = [
                (cid, (data, meta))
                for cid, (data, meta) in checkpoints
                if meta["created_at"] < before
            ]

        # Sort by created_at descending and limit
        checkpoints.sort(key=lambda x: x[1][1]["created_at"], reverse=True)
        checkpoints = checkpoints[:limit]

        for checkpoint_id, (data, meta) in checkpoints:
            yield CheckpointMetadata(
                checkpoint_id=meta["checkpoint_id"],
                session_id=meta["session_id"],
                created_at=datetime.fromisoformat(meta["created_at"]),
                version=meta.get("version", 0),
                phase=meta.get("phase", "unknown"),
                iteration=meta.get("iteration", 0),
                parent_id=meta.get("parent_id"),
            )

    async def delete(
        self,
        session_id: str,
        checkpoint_id: str | None = None,
    ) -> None:
        if session_id not in self._storage:
            return

        if checkpoint_id:
            self._storage[session_id].pop(checkpoint_id, None)
        else:
            del self._storage[session_id]


class SQLiteCheckpointSaver(BaseCheckpointSaver):
    """SQLite-based checkpoint saver for local persistence.

    Stores checkpoints in a SQLite database with:
    - Separate tables for metadata and data (blob)
    - Efficient querying by session_id
    - Automatic cleanup of old checkpoints
    """

    def __init__(
        self,
        db_path: str | Path,
        max_checkpoints_per_session: int = 100,
    ):
        """Initialize the SQLite saver.

        Args:
            db_path: Path to SQLite database file
            max_checkpoints_per_session: Maximum checkpoints to keep per session
        """
        self.db_path = Path(db_path)
        self.max_checkpoints = max_checkpoints_per_session
        self._initialized = False
        self._lock = asyncio.Lock()

    async def _ensure_initialized(self) -> None:
        """Ensure database tables exist."""
        if self._initialized:
            return

        async with self._lock:
            if self._initialized:
                return

            # Ensure parent directory exists
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS checkpoints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        checkpoint_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        version INTEGER DEFAULT 0,
                        phase TEXT,
                        iteration INTEGER DEFAULT 0,
                        parent_id TEXT,
                        data TEXT NOT NULL,
                        UNIQUE(session_id, checkpoint_id)
                    )
                """)

                await db.execute("""
                    CREATE INDEX IF NOT EXISTS idx_session_created
                    ON checkpoints(session_id, created_at DESC)
                """)

                await db.commit()

            self._initialized = True

    async def put(
        self,
        session_id: str,
        checkpoint_id: str,
        data: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await self._ensure_initialized()

        meta = metadata or {}
        created_at = datetime.now().isoformat()

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                INSERT OR REPLACE INTO checkpoints
                (checkpoint_id, session_id, created_at, version, phase, iteration, parent_id, data)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                checkpoint_id,
                session_id,
                created_at,
                meta.get("version", 0),
                meta.get("phase", "unknown"),
                meta.get("iteration", 0),
                meta.get("parent_id"),
                json.dumps(data),
            ))

            await db.commit()

            # Cleanup old checkpoints
            await self._cleanup_old_checkpoints(db, session_id)

    async def _cleanup_old_checkpoints(
        self,
        db: aiosqlite.Connection,
        session_id: str,
    ) -> None:
        """Remove old checkpoints exceeding the limit."""
        await db.execute("""
            DELETE FROM checkpoints
            WHERE session_id = ?
            AND id NOT IN (
                SELECT id FROM checkpoints
                WHERE session_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            )
        """, (session_id, session_id, self.max_checkpoints))

        await db.commit()

    async def get(
        self,
        session_id: str,
        checkpoint_id: str | None = None,
    ) -> Checkpoint | None:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            if checkpoint_id:
                cursor = await db.execute("""
                    SELECT * FROM checkpoints
                    WHERE session_id = ? AND checkpoint_id = ?
                """, (session_id, checkpoint_id))
            else:
                cursor = await db.execute("""
                    SELECT * FROM checkpoints
                    WHERE session_id = ?
                    ORDER BY created_at DESC
                    LIMIT 1
                """, (session_id,))

            row = await cursor.fetchone()

            if not row:
                return None

            return Checkpoint(
                metadata=CheckpointMetadata(
                    checkpoint_id=row["checkpoint_id"],
                    session_id=row["session_id"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    version=row["version"],
                    phase=row["phase"],
                    iteration=row["iteration"],
                    parent_id=row["parent_id"],
                ),
                data=json.loads(row["data"]),
            )

    async def list(
        self,
        session_id: str,
        limit: int = 10,
        before: str | None = None,
    ) -> AsyncIterator[CheckpointMetadata]:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            if before:
                cursor = await db.execute("""
                    SELECT checkpoint_id, session_id, created_at, version, phase, iteration, parent_id
                    FROM checkpoints
                    WHERE session_id = ? AND created_at < ?
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (session_id, before, limit))
            else:
                cursor = await db.execute("""
                    SELECT checkpoint_id, session_id, created_at, version, phase, iteration, parent_id
                    FROM checkpoints
                    WHERE session_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                """, (session_id, limit))

            async for row in cursor:
                yield CheckpointMetadata(
                    checkpoint_id=row["checkpoint_id"],
                    session_id=row["session_id"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    version=row["version"],
                    phase=row["phase"],
                    iteration=row["iteration"],
                    parent_id=row["parent_id"],
                )

    async def delete(
        self,
        session_id: str,
        checkpoint_id: str | None = None,
    ) -> None:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            if checkpoint_id:
                await db.execute("""
                    DELETE FROM checkpoints
                    WHERE session_id = ? AND checkpoint_id = ?
                """, (session_id, checkpoint_id))
            else:
                await db.execute("""
                    DELETE FROM checkpoints
                    WHERE session_id = ?
                """, (session_id,))

            await db.commit()


class SessionStore:
    """JSONL-based session history storage.

    Inspired by Nanobot's session manager.
    Reference: references/nanobot/nanobot/session/manager.py

    Stores conversation history in append-only JSONL format:
    - One file per session
    - Each line is a JSON object (message or event)
    - Easy to inspect and debug
    """

    def __init__(self, sessions_dir: str | Path):
        """Initialize the session store.

        Args:
            sessions_dir: Directory to store session files
        """
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _session_path(self, session_id: str) -> Path:
        """Get the file path for a session."""
        # Sanitize session_id for use as filename
        safe_id = session_id.replace("/", "_").replace(":", "_")
        return self.sessions_dir / f"{safe_id}.jsonl"

    async def append(self, session_id: str, entry: dict[str, Any]) -> None:
        """Append an entry to a session's history.

        Args:
            session_id: Session identifier
            entry: Entry to append (message, event, etc.)
        """
        path = self._session_path(session_id)

        # Add timestamp if not present
        if "timestamp" not in entry:
            entry["timestamp"] = datetime.now().isoformat()

        line = json.dumps(entry) + "\n"

        # Use aiofiles for async file I/O
        import aiofiles
        async with aiofiles.open(path, "a") as f:
            await f.write(line)

    async def load(self, session_id: str) -> list[dict[str, Any]]:
        """Load all entries for a session.

        Args:
            session_id: Session identifier

        Returns:
            List of entries in chronological order
        """
        path = self._session_path(session_id)

        if not path.exists():
            return []

        entries = []
        import aiofiles
        async with aiofiles.open(path, "r") as f:
            async for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        return entries

    async def clear(self, session_id: str) -> None:
        """Clear a session's history.

        Args:
            session_id: Session identifier
        """
        path = self._session_path(session_id)
        if path.exists():
            path.unlink()

    async def list_sessions(self) -> list[str]:
        """List all session IDs.

        Returns:
            List of session identifiers
        """
        sessions = []
        for path in self.sessions_dir.glob("*.jsonl"):
            # Convert filename back to session_id
            session_id = path.stem.replace("_", ":")
            sessions.append(session_id)
        return sessions

    async def get_metadata(self, session_id: str) -> dict[str, Any] | None:
        """Get metadata about a session.

        Args:
            session_id: Session identifier

        Returns:
            Metadata dict or None if session doesn't exist
        """
        path = self._session_path(session_id)

        if not path.exists():
            return None

        stat = path.stat()
        entries = await self.load(session_id)

        return {
            "session_id": session_id,
            "entry_count": len(entries),
            "file_size": stat.st_size,
            "created_at": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        }
