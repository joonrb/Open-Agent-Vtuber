"""Memory skill for managing agent memory.

Provides tools for storing and retrieving memories.
"""

from __future__ import annotations

import json
from typing import Any

from ..base import BaseSkill, skill_function


class MemorySkill(BaseSkill):
    """Memory operations: store, search, and manage memories.

    This skill requires a SemanticMemory instance to be injected.
    """

    def __init__(self, memory: Any = None):
        """Initialize memory skill.

        Args:
            memory: SemanticMemory instance (can be set later)
        """
        self._memory = memory

    @property
    def name(self) -> str:
        return "memory"

    @property
    def description(self) -> str:
        return "Store, search, and manage long-term memories"

    def set_memory(self, memory: Any) -> None:
        """Set the memory instance."""
        self._memory = memory

    def _require_memory(self) -> Any:
        """Get memory instance or raise error."""
        if self._memory is None:
            raise RuntimeError("Memory skill requires a SemanticMemory instance")
        return self._memory

    @skill_function(description="Store a fact or piece of information in memory")
    async def remember(
        self,
        content: str,
        collection: str = "general",
        key: str = "",
    ) -> str:
        """Store information in memory.

        Args:
            content: Information to remember
            collection: Memory collection (e.g., "facts", "preferences")
            key: Optional unique key (auto-generated if empty)

        Returns:
            Confirmation message
        """
        memory = self._require_memory()

        # Generate key from content hash if not provided
        if not key:
            import hashlib
            key = hashlib.sha256(content.encode()).hexdigest()[:12]

        await memory.save(
            collection=collection,
            key=key,
            content=content,
            source="agent",
        )

        return f"Stored in {collection}/{key}: {content[:50]}..."

    @skill_function(description="Search memories for relevant information")
    async def recall(
        self,
        query: str,
        collection: str = "",
        limit: int = 5,
    ) -> str:
        """Search memories.

        Args:
            query: Search query
            collection: Specific collection to search (empty = all)
            limit: Maximum results

        Returns:
            Matching memories formatted as text
        """
        memory = self._require_memory()

        collections = [collection] if collection else None
        results = await memory.search(query, collections, limit)

        if not results:
            return "No matching memories found."

        lines = [f"Found {len(results)} relevant memories:", ""]
        for i, result in enumerate(results, 1):
            r = result.record
            lines.append(f"{i}. [{r.collection}] {r.content}")
            lines.append(f"   (relevance: {result.relevance:.2f})")
            lines.append("")

        return "\n".join(lines)

    @skill_function(description="List all memories in a collection")
    async def list_memories(
        self,
        collection: str,
        limit: int = 20,
    ) -> str:
        """List memories in a collection.

        Args:
            collection: Collection to list
            limit: Maximum entries

        Returns:
            List of memories
        """
        memory = self._require_memory()

        records = []
        async for record in memory.store.list(collection, limit=limit):
            records.append(record)

        if not records:
            return f"No memories in collection '{collection}'"

        lines = [f"Memories in '{collection}' ({len(records)} entries):", ""]
        for r in records:
            preview = r.content[:60] + "..." if len(r.content) > 60 else r.content
            lines.append(f"- {r.id.split(':')[-1]}: {preview}")

        return "\n".join(lines)

    @skill_function(description="Delete a specific memory")
    async def forget(
        self,
        collection: str,
        key: str,
    ) -> str:
        """Delete a memory.

        Args:
            collection: Collection name
            key: Memory key

        Returns:
            Confirmation message
        """
        memory = self._require_memory()

        deleted = await memory.store.delete(collection, key)

        if deleted:
            return f"Deleted memory: {collection}/{key}"
        else:
            return f"Memory not found: {collection}/{key}"

    @skill_function(description="Get statistics about stored memories")
    async def memory_stats(self) -> str:
        """Get memory statistics.

        Returns:
            Statistics about memory usage
        """
        memory = self._require_memory()

        stats = await memory.store.get_stats()

        return json.dumps(stats, indent=2)

    @skill_function(description="List all memory collections")
    async def list_collections(self) -> str:
        """List all collections.

        Returns:
            List of collection names
        """
        memory = self._require_memory()

        collections = await memory.store.list_collections()

        if not collections:
            return "No collections found."

        return "Collections:\n" + "\n".join(f"- {c}" for c in collections)

    @skill_function(description="Get relevant context for a topic")
    async def get_context(
        self,
        topic: str,
        max_tokens: int = 1000,
    ) -> str:
        """Get context about a topic.

        Args:
            topic: Topic to get context for
            max_tokens: Maximum context length

        Returns:
            Relevant context as text
        """
        memory = self._require_memory()

        context = await memory.get_context(topic, max_tokens=max_tokens)

        if not context:
            return f"No context found for: {topic}"

        return f"Context for '{topic}':\n\n{context}"
