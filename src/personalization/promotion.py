"""Memory promotion system.

Automatically extracts and promotes important information from
conversations to long-term memory storage.

Inspired by Semantic Kernel's memory patterns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from providers.base import Message, MessageRole


class PromotionTarget(str, Enum):
    """Target collections for promoted memories."""
    USER_FACTS = "user_facts"
    PREFERENCES = "preferences"
    PROJECT_CONTEXT = "project_context"
    RELATIONSHIPS = "relationships"
    DECISIONS = "decisions"
    TASKS = "tasks"


@dataclass
class MemoryCandidate:
    """A candidate for memory promotion."""
    content: str
    target_collection: str
    confidence: float
    source: str  # "rule_match", "llm_extraction"
    key_hint: str | None = None  # Suggested key
    metadata: dict[str, Any] | None = None

    def generate_key(self) -> str:
        """Generate a key for this memory."""
        if self.key_hint:
            return self.key_hint

        # Generate from content hash
        import hashlib
        return hashlib.sha256(self.content.encode()).hexdigest()[:12]


@dataclass
class PromotionRule:
    """A rule for memory promotion."""
    name: str
    pattern: str
    target: PromotionTarget
    confidence: float
    key_extractor: str | None = None  # Regex group for key extraction
    enabled: bool = True


class MemoryPromoter:
    """Promote important information from conversations to long-term storage.

    Uses a combination of:
    1. Rule-based pattern matching (fast, high precision)
    2. Optional LLM-based extraction (for complex cases)

    Promotion criteria:
    - User facts (name, job, location, etc.)
    - Explicit preferences
    - Project context
    - Important decisions
    - Recurring tasks
    """

    DEFAULT_RULES = [
        # User facts
        PromotionRule(
            name="user_name",
            pattern=r"my name is (\w+)",
            target=PromotionTarget.USER_FACTS,
            confidence=0.95,
            key_extractor="name",
        ),
        PromotionRule(
            name="user_job",
            pattern=r"i (work as|am) (a |an )?(\w+)",
            target=PromotionTarget.USER_FACTS,
            confidence=0.9,
            key_extractor="job",
        ),
        PromotionRule(
            name="user_location",
            pattern=r"i (live|am located|am based) in (.+?)(?:\.|$|,)",
            target=PromotionTarget.USER_FACTS,
            confidence=0.9,
            key_extractor="location",
        ),
        PromotionRule(
            name="user_expertise",
            pattern=r"i('m| am) (experienced|expert|skilled) (in|at|with) (.+?)(?:\.|$|,)",
            target=PromotionTarget.USER_FACTS,
            confidence=0.85,
            key_extractor="expertise",
        ),

        # Preferences
        PromotionRule(
            name="preference_like",
            pattern=r"i (prefer|like|love|enjoy) (.+?)(?:\.|$|,)",
            target=PromotionTarget.PREFERENCES,
            confidence=0.85,
        ),
        PromotionRule(
            name="preference_dislike",
            pattern=r"i (don'?t like|hate|dislike|avoid) (.+?)(?:\.|$|,)",
            target=PromotionTarget.PREFERENCES,
            confidence=0.85,
        ),
        PromotionRule(
            name="preference_always",
            pattern=r"i always (.+?)(?:\.|$|,)",
            target=PromotionTarget.PREFERENCES,
            confidence=0.8,
        ),
        PromotionRule(
            name="preference_never",
            pattern=r"i never (.+?)(?:\.|$|,)",
            target=PromotionTarget.PREFERENCES,
            confidence=0.8,
        ),

        # Project context
        PromotionRule(
            name="project_description",
            pattern=r"(this|the|my) project (is|does|aims to) (.+?)(?:\.|$)",
            target=PromotionTarget.PROJECT_CONTEXT,
            confidence=0.85,
        ),
        PromotionRule(
            name="project_tech",
            pattern=r"(we|i)'?m? using (.+?) for (this|the) project",
            target=PromotionTarget.PROJECT_CONTEXT,
            confidence=0.8,
        ),
        PromotionRule(
            name="project_structure",
            pattern=r"the (codebase|project|app) (structure|layout|organization) is (.+?)(?:\.|$)",
            target=PromotionTarget.PROJECT_CONTEXT,
            confidence=0.8,
        ),

        # Relationships
        PromotionRule(
            name="relationship",
            pattern=r"(\w+) is my (friend|colleague|boss|manager|partner|wife|husband|child|parent)",
            target=PromotionTarget.RELATIONSHIPS,
            confidence=0.9,
        ),

        # Decisions
        PromotionRule(
            name="decision",
            pattern=r"(let'?s|we'?ll|i'?ll|we should) (go with|use|implement|choose) (.+?)(?:\.|$)",
            target=PromotionTarget.DECISIONS,
            confidence=0.75,
        ),

        # Tasks
        PromotionRule(
            name="recurring_task",
            pattern=r"(every|each) (day|week|month|morning|evening) i (.+?)(?:\.|$)",
            target=PromotionTarget.TASKS,
            confidence=0.8,
        ),
    ]

    def __init__(
        self,
        rules: list[PromotionRule] | None = None,
        min_confidence: float = 0.7,
    ):
        """Initialize memory promoter.

        Args:
            rules: Custom rules (uses defaults if None)
            min_confidence: Minimum confidence to promote
        """
        self.rules = rules or self.DEFAULT_RULES
        self.min_confidence = min_confidence

    def evaluate_message(self, message: Message) -> list[MemoryCandidate]:
        """Evaluate a message for memory promotion.

        Args:
            message: Message to evaluate

        Returns:
            List of MemoryCandidate objects
        """
        # Only evaluate user messages
        if message.role != MessageRole.USER:
            return []

        return self.evaluate_text(message.content)

    def evaluate_text(self, text: str) -> list[MemoryCandidate]:
        """Evaluate text for memory promotion.

        Args:
            text: Text to evaluate

        Returns:
            List of MemoryCandidate objects
        """
        candidates = []
        text_lower = text.lower()

        for rule in self.rules:
            if not rule.enabled:
                continue

            match = re.search(rule.pattern, text_lower, re.IGNORECASE)
            if match:
                # Extract the matched content
                content = match.group(0)

                # Determine key hint
                key_hint = rule.key_extractor

                candidate = MemoryCandidate(
                    content=content.strip(),
                    target_collection=rule.target.value,
                    confidence=rule.confidence,
                    source="rule_match",
                    key_hint=key_hint,
                    metadata={
                        "rule_name": rule.name,
                        "matched_at": datetime.now().isoformat(),
                    },
                )

                # Only add if meets confidence threshold
                if candidate.confidence >= self.min_confidence:
                    candidates.append(candidate)

        return candidates

    def evaluate_conversation(
        self,
        messages: list[Message],
        limit: int = 10,
    ) -> list[MemoryCandidate]:
        """Evaluate recent conversation for memory promotion.

        Args:
            messages: Conversation messages
            limit: Number of recent messages to evaluate

        Returns:
            List of MemoryCandidate objects
        """
        candidates = []

        # Evaluate last N user messages
        user_messages = [m for m in messages if m.role == MessageRole.USER]
        for message in user_messages[-limit:]:
            candidates.extend(self.evaluate_message(message))

        # Deduplicate by content
        seen = set()
        unique = []
        for c in candidates:
            if c.content not in seen:
                seen.add(c.content)
                unique.append(c)

        return unique

    def add_rule(self, rule: PromotionRule) -> None:
        """Add a custom promotion rule.

        Args:
            rule: Rule to add
        """
        self.rules.append(rule)

    def remove_rule(self, name: str) -> bool:
        """Remove a rule by name.

        Args:
            name: Rule name to remove

        Returns:
            True if removed, False if not found
        """
        for i, rule in enumerate(self.rules):
            if rule.name == name:
                self.rules.pop(i)
                return True
        return False

    def disable_rule(self, name: str) -> bool:
        """Disable a rule by name.

        Args:
            name: Rule name to disable

        Returns:
            True if disabled, False if not found
        """
        for rule in self.rules:
            if rule.name == name:
                rule.enabled = False
                return True
        return False


class ConversationAnalyzer:
    """Analyze conversations for insights and memory opportunities.

    Provides higher-level analysis beyond simple pattern matching.
    """

    def __init__(self, promoter: MemoryPromoter | None = None):
        """Initialize analyzer.

        Args:
            promoter: Memory promoter to use
        """
        self.promoter = promoter or MemoryPromoter()

    def analyze(
        self,
        messages: list[Message],
    ) -> dict[str, Any]:
        """Analyze a conversation.

        Args:
            messages: Conversation messages

        Returns:
            Analysis results including memory candidates
        """
        # Get promotion candidates
        candidates = self.promoter.evaluate_conversation(messages)

        # Count message types
        user_count = sum(1 for m in messages if m.role == MessageRole.USER)
        assistant_count = sum(1 for m in messages if m.role == MessageRole.ASSISTANT)
        tool_count = sum(1 for m in messages if m.role == MessageRole.TOOL)

        # Analyze topics (simple keyword extraction)
        all_text = " ".join(m.content for m in messages if m.content)
        topics = self._extract_topics(all_text)

        return {
            "message_counts": {
                "user": user_count,
                "assistant": assistant_count,
                "tool": tool_count,
                "total": len(messages),
            },
            "memory_candidates": candidates,
            "candidate_count": len(candidates),
            "topics": topics,
            "by_collection": self._group_by_collection(candidates),
        }

    def _extract_topics(self, text: str) -> list[str]:
        """Extract likely topics from text.

        Simple keyword extraction - could be enhanced with NLP.
        """
        # Common technical terms to look for
        tech_terms = [
            "python", "javascript", "typescript", "rust", "go", "java",
            "api", "database", "server", "frontend", "backend",
            "docker", "kubernetes", "aws", "cloud",
            "git", "github", "testing", "deployment",
            "machine learning", "ai", "data", "analytics",
        ]

        text_lower = text.lower()
        found = []

        for term in tech_terms:
            if term in text_lower:
                found.append(term)

        return found[:10]  # Top 10

    def _group_by_collection(
        self,
        candidates: list[MemoryCandidate],
    ) -> dict[str, list[MemoryCandidate]]:
        """Group candidates by target collection."""
        grouped: dict[str, list[MemoryCandidate]] = {}

        for c in candidates:
            if c.target_collection not in grouped:
                grouped[c.target_collection] = []
            grouped[c.target_collection].append(c)

        return grouped
