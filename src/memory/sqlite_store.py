"""SQLite-based memory store implementation.

Provides local-first storage with:
- Full-text search (FTS5)
- Basic vector similarity (without external dependencies)
- JSON metadata storage

For production vector search, consider integrating:
- sqlite-vec extension
- Chromadb
- Qdrant
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime
from typing import Any, AsyncIterator

import aiosqlite

from .store import MemoryStore, MemoryRecord, MemorySearchResult


class SQLiteMemoryStore(MemoryStore):
    """SQLite-based memory store with FTS5 full-text search.

    Features:
    - Persistent local storage
    - Full-text search for keyword queries
    - Basic cosine similarity for embeddings (without extensions)
    - JSON metadata with filtering

    Tables:
    - collections: Collection metadata
    - memories: Main record storage
    - memories_fts: FTS5 virtual table for full-text search
    """

    def __init__(
        self,
        db_path: str,
        embedding_dim: int = 1536,
    ):
        """Initialize the SQLite memory store.

        Args:
            db_path: Path to SQLite database file
            embedding_dim: Dimension of embedding vectors
        """
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self._initialized = False
        self._lock = asyncio.Lock()

    async def _ensure_initialized(self) -> None:
        """Ensure database tables exist."""
        if self._initialized:
            return

        async with self._lock:
            if self._initialized:
                return

            async with aiosqlite.connect(self.db_path) as db:
                # Collections table
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS collections (
                        name TEXT PRIMARY KEY,
                        metadata TEXT,
                        created_at TEXT NOT NULL
                    )
                """)

                # Main memories table
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS memories (
                        id TEXT PRIMARY KEY,
                        collection TEXT NOT NULL,
                        key TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata TEXT,
                        embedding TEXT,
                        source TEXT DEFAULT 'user',
                        timestamp TEXT NOT NULL,
                        UNIQUE(collection, key),
                        FOREIGN KEY(collection) REFERENCES collections(name)
                    )
                """)

                # FTS5 virtual table for full-text search
                await db.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                    USING fts5(
                        id,
                        collection,
                        key,
                        content,
                        content=memories,
                        content_rowid=rowid
                    )
                """)

                # Triggers to keep FTS in sync
                await db.execute("""
                    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                        INSERT INTO memories_fts(rowid, id, collection, key, content)
                        VALUES (NEW.rowid, NEW.id, NEW.collection, NEW.key, NEW.content);
                    END
                """)

                await db.execute("""
                    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, id, collection, key, content)
                        VALUES('delete', OLD.rowid, OLD.id, OLD.collection, OLD.key, OLD.content);
                    END
                """)

                await db.execute("""
                    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, id, collection, key, content)
                        VALUES('delete', OLD.rowid, OLD.id, OLD.collection, OLD.key, OLD.content);
                        INSERT INTO memories_fts(rowid, id, collection, key, content)
                        VALUES (NEW.rowid, NEW.id, NEW.collection, NEW.key, NEW.content);
                    END
                """)

                # Indexes
                await db.execute("""
                    CREATE INDEX IF NOT EXISTS idx_memories_collection
                    ON memories(collection)
                """)

                await db.execute("""
                    CREATE INDEX IF NOT EXISTS idx_memories_timestamp
                    ON memories(timestamp DESC)
                """)

                await db.commit()

            self._initialized = True

    # --- Basic CRUD Operations ---

    async def save(
        self,
        collection: str,
        key: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
        source: str = "user",
    ) -> MemoryRecord:
        await self._ensure_initialized()

        record_id = f"{collection}:{key}"
        timestamp = datetime.now()

        async with aiosqlite.connect(self.db_path) as db:
            # Ensure collection exists
            await db.execute("""
                INSERT OR IGNORE INTO collections (name, metadata, created_at)
                VALUES (?, '{}', ?)
            """, (collection, timestamp.isoformat()))

            # Insert or update memory
            await db.execute("""
                INSERT OR REPLACE INTO memories
                (id, collection, key, content, metadata, embedding, source, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record_id,
                collection,
                key,
                content,
                json.dumps(metadata or {}),
                json.dumps(embedding) if embedding else None,
                source,
                timestamp.isoformat(),
            ))

            await db.commit()

        return MemoryRecord(
            id=record_id,
            collection=collection,
            content=content,
            metadata=metadata or {},
            embedding=embedding,
            timestamp=timestamp,
            source=source,
        )

    async def get(
        self,
        collection: str,
        key: str,
    ) -> MemoryRecord | None:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("""
                SELECT * FROM memories
                WHERE collection = ? AND key = ?
            """, (collection, key))

            row = await cursor.fetchone()

            if not row:
                return None

            return self._row_to_record(row)

    async def delete(
        self,
        collection: str,
        key: str,
    ) -> bool:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                DELETE FROM memories
                WHERE collection = ? AND key = ?
            """, (collection, key))

            await db.commit()

            return cursor.rowcount > 0

    async def exists(
        self,
        collection: str,
        key: str,
    ) -> bool:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                SELECT 1 FROM memories
                WHERE collection = ? AND key = ?
            """, (collection, key))

            return await cursor.fetchone() is not None

    # --- Collection Operations ---

    async def create_collection(
        self,
        collection: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                INSERT OR REPLACE INTO collections (name, metadata, created_at)
                VALUES (?, ?, ?)
            """, (
                collection,
                json.dumps(metadata or {}),
                datetime.now().isoformat(),
            ))

            await db.commit()

    async def delete_collection(
        self,
        collection: str,
    ) -> bool:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            # Delete memories first
            await db.execute("""
                DELETE FROM memories WHERE collection = ?
            """, (collection,))

            # Delete collection
            cursor = await db.execute("""
                DELETE FROM collections WHERE name = ?
            """, (collection,))

            await db.commit()

            return cursor.rowcount > 0

    async def list_collections(self) -> list[str]:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("""
                SELECT name FROM collections ORDER BY name
            """)

            rows = await cursor.fetchall()
            return [row[0] for row in rows]

    # --- Search Operations ---

    async def search(
        self,
        query: str,
        collections: list[str] | None = None,
        limit: int = 10,
        min_relevance: float = 0.0,
        filter: dict[str, Any] | None = None,
    ) -> list[MemorySearchResult]:
        await self._ensure_initialized()

        results: list[MemorySearchResult] = []

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            # Build FTS query
            # Escape special FTS characters
            safe_query = query.replace('"', '""')

            if collections:
                placeholders = ",".join("?" for _ in collections)
                sql = f"""
                    SELECT m.*, bm25(memories_fts) as score
                    FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.id
                    WHERE memories_fts MATCH ?
                    AND m.collection IN ({placeholders})
                    ORDER BY score
                    LIMIT ?
                """
                params = [f'"{safe_query}"', *collections, limit]
            else:
                sql = """
                    SELECT m.*, bm25(memories_fts) as score
                    FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.id
                    WHERE memories_fts MATCH ?
                    ORDER BY score
                    LIMIT ?
                """
                params = [f'"{safe_query}"', limit]

            try:
                cursor = await db.execute(sql, params)
                rows = await cursor.fetchall()

                for row in rows:
                    # BM25 scores are negative (lower is better)
                    # Convert to 0-1 relevance score
                    bm25_score = row["score"]
                    relevance = 1.0 / (1.0 + abs(bm25_score))

                    if relevance < min_relevance:
                        continue

                    record = self._row_to_record(row)

                    # Apply metadata filter if provided
                    if filter and not self._matches_filter(record.metadata, filter):
                        continue

                    results.append(MemorySearchResult(
                        record=record,
                        relevance=relevance,
                        match_type="keyword",
                    ))

            except aiosqlite.OperationalError:
                # FTS query failed (e.g., no results)
                pass

        return results

    async def list(
        self,
        collection: str,
        limit: int = 100,
        offset: int = 0,
        filter: dict[str, Any] | None = None,
    ) -> AsyncIterator[MemoryRecord]:
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            cursor = await db.execute("""
                SELECT * FROM memories
                WHERE collection = ?
                ORDER BY timestamp DESC
                LIMIT ? OFFSET ?
            """, (collection, limit, offset))

            async for row in cursor:
                record = self._row_to_record(row)

                # Apply filter if provided
                if filter and not self._matches_filter(record.metadata, filter):
                    continue

                yield record

    # --- Helper Methods ---

    def _row_to_record(self, row: aiosqlite.Row) -> MemoryRecord:
        """Convert a database row to a MemoryRecord."""
        embedding = None
        if row["embedding"]:
            embedding = json.loads(row["embedding"])

        metadata = {}
        if row["metadata"]:
            metadata = json.loads(row["metadata"])

        return MemoryRecord(
            id=row["id"],
            collection=row["collection"],
            content=row["content"],
            metadata=metadata,
            embedding=embedding,
            timestamp=datetime.fromisoformat(row["timestamp"]),
            source=row["source"],
        )

    def _matches_filter(
        self,
        metadata: dict[str, Any],
        filter: dict[str, Any],
    ) -> bool:
        """Check if metadata matches the filter criteria."""
        for key, value in filter.items():
            if key not in metadata:
                return False
            if metadata[key] != value:
                return False
        return True

    def _cosine_similarity(
        self,
        vec1: list[float],
        vec2: list[float],
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    async def vector_search(
        self,
        embedding: list[float],
        collections: list[str] | None = None,
        limit: int = 10,
        min_relevance: float = 0.0,
    ) -> list[MemorySearchResult]:
        """Search using embedding similarity (alias for search_by_embedding).

        Note: This is a basic implementation that loads all embeddings
        into memory. For production, use a proper vector database.

        Args:
            embedding: Query embedding vector
            collections: Collections to search
            limit: Maximum results
            min_relevance: Minimum similarity threshold

        Returns:
            List of search results sorted by similarity
        """
        return await self.search_by_embedding(
            embedding=embedding,
            collections=collections,
            limit=limit,
            min_relevance=min_relevance,
        )

    async def search_by_embedding(
        self,
        embedding: list[float],
        collections: list[str] | None = None,
        limit: int = 10,
        min_relevance: float = 0.0,
    ) -> list[MemorySearchResult]:
        """Search using embedding similarity.

        Note: This is a basic implementation that loads all embeddings
        into memory. For production, use a proper vector database.

        Args:
            embedding: Query embedding vector
            collections: Collections to search
            limit: Maximum results
            min_relevance: Minimum similarity threshold

        Returns:
            List of search results sorted by similarity
        """
        await self._ensure_initialized()

        results: list[tuple[MemoryRecord, float]] = []

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            if collections:
                placeholders = ",".join("?" for _ in collections)
                sql = f"""
                    SELECT * FROM memories
                    WHERE collection IN ({placeholders})
                    AND embedding IS NOT NULL
                """
                cursor = await db.execute(sql, collections)
            else:
                sql = """
                    SELECT * FROM memories
                    WHERE embedding IS NOT NULL
                """
                cursor = await db.execute(sql)

            async for row in cursor:
                record = self._row_to_record(row)
                if record.embedding:
                    similarity = self._cosine_similarity(embedding, record.embedding)
                    if similarity >= min_relevance:
                        results.append((record, similarity))

        # Sort by similarity descending and take top-k
        results.sort(key=lambda x: x[1], reverse=True)
        results = results[:limit]

        return [
            MemorySearchResult(
                record=record,
                relevance=score,
                match_type="semantic",
            )
            for record, score in results
        ]

    async def get_stats(self, collection: str | None = None) -> dict[str, Any]:
        """Get storage statistics."""
        await self._ensure_initialized()

        async with aiosqlite.connect(self.db_path) as db:
            if collection:
                cursor = await db.execute("""
                    SELECT COUNT(*) as count,
                           SUM(LENGTH(content)) as content_size,
                           SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END) as with_embeddings
                    FROM memories WHERE collection = ?
                """, (collection,))
            else:
                cursor = await db.execute("""
                    SELECT COUNT(*) as count,
                           SUM(LENGTH(content)) as content_size,
                           SUM(CASE WHEN embedding IS NOT NULL THEN 1 ELSE 0 END) as with_embeddings
                    FROM memories
                """)

            row = await cursor.fetchone()

            collections_cursor = await db.execute("""
                SELECT COUNT(*) FROM collections
            """)
            collections_count = (await collections_cursor.fetchone())[0]

            return {
                "collections": collections_count,
                "total_records": row[0] or 0,
                "content_size_bytes": row[1] or 0,
                "records_with_embeddings": row[2] or 0,
            }
