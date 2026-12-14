"""Abstract memory store interface.

Inspired by Semantic Kernel's memory architecture.
References:
- references/semantic-kernel/python/semantic_kernel/memory/memory_store_base.py
- references/semantic-kernel/python/semantic_kernel/data/vector.py

Key design principles:
- Memory retrieval, not dumping (selective queries)
- Separation of semantic (embeddings) and structured (key-value) memory
- Clear contracts for storage operations
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator


@dataclass
class MemoryRecord:
    """A single memory record.

    Represents stored information with optional embeddings
    for semantic search.
    """

    id: str
    collection: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = "user"  # user, agent, system


@dataclass
class MemorySearchResult:
    """Result from a memory search operation.

    Includes relevance score for ranking.
    """

    record: MemoryRecord
    relevance: float  # 0.0 to 1.0
    match_type: str = "semantic"  # semantic, keyword, exact


class MemoryStore(ABC):
    """Abstract base class for memory storage.

    Implementations should support:
    - Key-value storage by collection/key
    - Semantic search using embeddings
    - Keyword/full-text search
    - Metadata filtering

    The design follows Semantic Kernel's principle of
    memory retrieval (not dumping) - always query with
    limits and relevance thresholds.
    """

    # --- Basic CRUD Operations ---

    @abstractmethod
    async def save(
        self,
        collection: str,
        key: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
        source: str = "user",
    ) -> MemoryRecord:
        """Store a memory record.

        Args:
            collection: Collection/namespace for the record
            key: Unique key within the collection
            content: Text content to store
            metadata: Optional metadata dict
            embedding: Optional pre-computed embedding
            source: Source of the memory (user, agent, system)

        Returns:
            The created MemoryRecord
        """
        ...

    @abstractmethod
    async def get(
        self,
        collection: str,
        key: str,
    ) -> MemoryRecord | None:
        """Retrieve a specific record by key.

        Args:
            collection: Collection name
            key: Record key

        Returns:
            MemoryRecord if found, None otherwise
        """
        ...

    @abstractmethod
    async def delete(
        self,
        collection: str,
        key: str,
    ) -> bool:
        """Delete a specific record.

        Args:
            collection: Collection name
            key: Record key

        Returns:
            True if deleted, False if not found
        """
        ...

    @abstractmethod
    async def exists(
        self,
        collection: str,
        key: str,
    ) -> bool:
        """Check if a record exists.

        Args:
            collection: Collection name
            key: Record key

        Returns:
            True if exists, False otherwise
        """
        ...

    # --- Collection Operations ---

    @abstractmethod
    async def create_collection(
        self,
        collection: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create a new collection.

        Args:
            collection: Collection name
            metadata: Optional collection metadata
        """
        ...

    @abstractmethod
    async def delete_collection(
        self,
        collection: str,
    ) -> bool:
        """Delete a collection and all its records.

        Args:
            collection: Collection name

        Returns:
            True if deleted, False if not found
        """
        ...

    @abstractmethod
    async def list_collections(self) -> list[str]:
        """List all collection names.

        Returns:
            List of collection names
        """
        ...

    # --- Search Operations ---

    @abstractmethod
    async def search(
        self,
        query: str,
        collections: list[str] | None = None,
        limit: int = 10,
        min_relevance: float = 0.0,
        filter: dict[str, Any] | None = None,
    ) -> list[MemorySearchResult]:
        """Search for relevant memories.

        This is the primary retrieval method - always use limits
        and relevance thresholds rather than dumping all memories.

        Args:
            query: Search query text
            collections: Collections to search (None = all)
            limit: Maximum results to return
            min_relevance: Minimum relevance score (0-1)
            filter: Optional metadata filters

        Returns:
            List of MemorySearchResult sorted by relevance
        """
        ...

    @abstractmethod
    async def list(
        self,
        collection: str,
        limit: int = 100,
        offset: int = 0,
        filter: dict[str, Any] | None = None,
    ) -> AsyncIterator[MemoryRecord]:
        """List records in a collection.

        Use with caution - prefer search() for retrieval.

        Args:
            collection: Collection name
            limit: Maximum records to return
            offset: Number of records to skip
            filter: Optional metadata filters

        Yields:
            MemoryRecord objects
        """
        ...

    # --- Bulk Operations ---

    async def save_many(
        self,
        records: list[tuple[str, str, str, dict[str, Any] | None]],
    ) -> list[MemoryRecord]:
        """Save multiple records.

        Default implementation calls save() in sequence.
        Implementations may override for batch optimization.

        Args:
            records: List of (collection, key, content, metadata) tuples

        Returns:
            List of created MemoryRecords
        """
        results = []
        for collection, key, content, metadata in records:
            record = await self.save(collection, key, content, metadata)
            results.append(record)
        return results

    async def delete_many(
        self,
        keys: list[tuple[str, str]],
    ) -> int:
        """Delete multiple records.

        Args:
            keys: List of (collection, key) tuples

        Returns:
            Number of records deleted
        """
        count = 0
        for collection, key in keys:
            if await self.delete(collection, key):
                count += 1
        return count

    # --- Utility Methods ---

    async def get_stats(self, collection: str | None = None) -> dict[str, Any]:
        """Get storage statistics.

        Args:
            collection: Specific collection, or None for all

        Returns:
            Statistics dict
        """
        collections = [collection] if collection else await self.list_collections()
        total_records = 0

        for coll in collections:
            count = 0
            async for _ in self.list(coll):
                count += 1
            total_records += count

        return {
            "collections": len(collections),
            "total_records": total_records,
        }
