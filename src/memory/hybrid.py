"""Hybrid memory retrieval combining vector and keyword search.

Implements Reciprocal Rank Fusion (RRF) for combining results from:
- Vector similarity search (semantic)
- FTS5 full-text search (keyword)

Inspired by OpenClaw's hybrid search approach.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from .store import MemoryRecord, MemorySearchResult, MemoryStore
from providers.embeddings import EmbeddingProvider


@dataclass
class HybridSearchConfig:
    """Configuration for hybrid search."""
    vector_weight: float = 0.7  # Weight for vector results (0-1)
    keyword_weight: float = 0.3  # Weight for keyword results (0-1)
    rrf_k: int = 60  # RRF constant (higher = more weight to lower ranks)
    min_relevance: float = 0.0  # Minimum relevance score to include


class SemanticMemory:
    """Hybrid memory retrieval with vector and keyword search.

    Combines:
    - Vector similarity using embeddings
    - FTS5 full-text search for keyword matching
    - Reciprocal Rank Fusion for result merging
    """

    def __init__(
        self,
        store: MemoryStore,
        embedding_provider: EmbeddingProvider,
        config: HybridSearchConfig | None = None,
    ):
        self.store = store
        self.embeddings = embedding_provider
        self.config = config or HybridSearchConfig()

    async def save(
        self,
        collection: str,
        key: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        source: str = "user",
    ) -> MemoryRecord:
        """Save content with automatic embedding generation.

        Args:
            collection: Collection name
            key: Unique key within collection
            content: Text content to store
            metadata: Optional metadata dict
            source: Source of the content ("user", "agent", "system")

        Returns:
            The saved MemoryRecord
        """
        # Generate embedding
        embedding = await self.embeddings.embed_single(content)

        # Save to store
        await self.store.save(
            collection=collection,
            key=key,
            content=content,
            metadata=metadata,
            embedding=embedding,
            source=source,
        )

        # Return the record
        record = await self.store.get(collection, key)
        if record is None:
            raise RuntimeError(f"Failed to retrieve saved record: {collection}:{key}")
        return record

    async def search(
        self,
        query: str,
        collections: list[str] | None = None,
        limit: int = 10,
        use_vector: bool = True,
        use_keyword: bool = True,
    ) -> list[MemorySearchResult]:
        """Search memories using hybrid retrieval.

        Args:
            query: Search query string
            collections: Collections to search (None = all)
            limit: Maximum results to return
            use_vector: Include vector similarity search
            use_keyword: Include keyword/FTS5 search

        Returns:
            List of MemorySearchResult sorted by relevance
        """
        # If only one method, use it directly
        if use_vector and not use_keyword:
            query_embedding = await self.embeddings.embed_single(query)
            return await self.store.vector_search(
                embedding=query_embedding,
                collections=collections,
                limit=limit,
                min_relevance=self.config.min_relevance,
            )

        if use_keyword and not use_vector:
            return await self.store.search(
                query=query,
                collections=collections,
                limit=limit,
                min_relevance=self.config.min_relevance,
            )

        # Hybrid search: run both in parallel
        query_embedding = await self.embeddings.embed_single(query)

        vector_task = self.store.vector_search(
            embedding=query_embedding,
            collections=collections,
            limit=limit * 2,  # Get more for fusion
            min_relevance=0.0,  # Filter after fusion
        )

        keyword_task = self.store.search(
            query=query,
            collections=collections,
            limit=limit * 2,
            min_relevance=0.0,
        )

        vector_results, keyword_results = await asyncio.gather(
            vector_task, keyword_task
        )

        # Fuse results using RRF
        fused = self._rrf_fusion(vector_results, keyword_results)

        # Filter by minimum relevance and limit
        filtered = [
            r for r in fused
            if r.relevance >= self.config.min_relevance
        ]

        return filtered[:limit]

    def _rrf_fusion(
        self,
        vector_results: list[MemorySearchResult],
        keyword_results: list[MemorySearchResult],
    ) -> list[MemorySearchResult]:
        """Combine results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank_i)) for each result list

        Args:
            vector_results: Results from vector search
            keyword_results: Results from keyword search

        Returns:
            Fused and re-ranked results
        """
        k = self.config.rrf_k
        scores: dict[str, float] = {}
        records: dict[str, MemoryRecord] = {}

        # Process vector results
        for rank, result in enumerate(vector_results, start=1):
            record_id = result.record.id
            rrf_score = self.config.vector_weight / (k + rank)
            scores[record_id] = scores.get(record_id, 0) + rrf_score
            records[record_id] = result.record

        # Process keyword results
        for rank, result in enumerate(keyword_results, start=1):
            record_id = result.record.id
            rrf_score = self.config.keyword_weight / (k + rank)
            scores[record_id] = scores.get(record_id, 0) + rrf_score
            records[record_id] = result.record

        # Sort by fused score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        # Normalize scores to 0-1 range
        if sorted_ids:
            max_score = scores[sorted_ids[0]]
            min_score = scores[sorted_ids[-1]]
            score_range = max_score - min_score if max_score > min_score else 1.0

        # Build result list
        results = []
        for record_id in sorted_ids:
            normalized_score = (scores[record_id] - min_score) / score_range if score_range > 0 else 1.0
            results.append(MemorySearchResult(
                record=records[record_id],
                relevance=normalized_score,
            ))

        return results

    async def search_similar(
        self,
        record: MemoryRecord,
        collections: list[str] | None = None,
        limit: int = 5,
        exclude_self: bool = True,
    ) -> list[MemorySearchResult]:
        """Find memories similar to a given record.

        Args:
            record: Reference record to find similar memories for
            collections: Collections to search
            limit: Maximum results
            exclude_self: Exclude the reference record from results

        Returns:
            List of similar memories
        """
        if record.embedding is None:
            # Generate embedding if not present
            embedding = await self.embeddings.embed_single(record.content)
        else:
            embedding = record.embedding

        results = await self.store.vector_search(
            embedding=embedding,
            collections=collections,
            limit=limit + (1 if exclude_self else 0),
            min_relevance=self.config.min_relevance,
        )

        if exclude_self:
            results = [r for r in results if r.record.id != record.id]

        return results[:limit]

    async def get_context(
        self,
        query: str,
        collections: list[str] | None = None,
        max_tokens: int = 2000,
        limit: int = 10,
    ) -> str:
        """Get relevant context for a query as formatted text.

        Args:
            query: The query to find context for
            collections: Collections to search
            max_tokens: Approximate max tokens for context
            limit: Max number of memories to include

        Returns:
            Formatted context string
        """
        results = await self.search(query, collections, limit)

        if not results:
            return ""

        # Build context string, respecting approximate token limit
        # Rough estimate: 1 token ≈ 4 characters
        char_limit = max_tokens * 4
        context_parts = []
        total_chars = 0

        for result in results:
            entry = f"[{result.record.collection}] {result.record.content}"
            if total_chars + len(entry) > char_limit:
                break
            context_parts.append(entry)
            total_chars += len(entry) + 1  # +1 for newline

        return "\n".join(context_parts)
