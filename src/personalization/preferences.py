"""User preference tracking and learning.

Tracks explicit and inferred user preferences over time,
storing them in memory for personalization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from memory.store import MemoryStore


class PreferenceSource(str, Enum):
    """Source of a preference."""
    EXPLICIT = "explicit"  # User directly stated
    INFERRED = "inferred"  # Learned from behavior
    DEFAULT = "default"    # System default


class PreferenceCategory(str, Enum):
    """Categories of preferences."""
    COMMUNICATION = "communication"  # Response style, verbosity
    CODING = "coding"                # Code style, languages
    WORKFLOW = "workflow"            # How tasks are handled
    CONTENT = "content"              # Topics, interests
    TOOLS = "tools"                  # Tool usage preferences
    SCHEDULE = "schedule"            # Time-related preferences


@dataclass
class Preference:
    """A single preference entry."""
    category: str
    key: str
    value: Any
    confidence: float  # 0-1, how certain we are
    source: PreferenceSource
    updated_at: datetime

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "category": self.category,
            "key": self.key,
            "value": self.value,
            "confidence": self.confidence,
            "source": self.source.value,
            "updated_at": self.updated_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Preference:
        """Create from dictionary."""
        return cls(
            category=data["category"],
            key=data["key"],
            value=data["value"],
            confidence=data.get("confidence", 0.5),
            source=PreferenceSource(data.get("source", "inferred")),
            updated_at=datetime.fromisoformat(data["updated_at"]) if "updated_at" in data else datetime.now(),
        )


class PreferenceTracker:
    """Track and learn user preferences over time.

    Stores preferences in the memory system, allowing:
    - Explicit preference recording (user tells us)
    - Inferred preference learning (patterns in behavior)
    - Preference retrieval for personalization
    - Confidence-based preference merging
    """

    COLLECTION = "user_preferences"

    # Common preference definitions with defaults
    KNOWN_PREFERENCES = {
        # Communication preferences
        "communication:verbosity": {"default": "normal", "options": ["minimal", "normal", "detailed"]},
        "communication:formality": {"default": "balanced", "options": ["casual", "balanced", "formal"]},
        "communication:explanations": {"default": True, "type": "bool"},
        "communication:examples": {"default": True, "type": "bool"},

        # Coding preferences
        "coding:language": {"default": "python", "type": "string"},
        "coding:style": {"default": "clean", "options": ["minimal", "clean", "documented"]},
        "coding:comments": {"default": True, "type": "bool"},
        "coding:type_hints": {"default": True, "type": "bool"},

        # Workflow preferences
        "workflow:confirmations": {"default": True, "type": "bool"},
        "workflow:step_by_step": {"default": False, "type": "bool"},
        "workflow:auto_execute": {"default": False, "type": "bool"},
    }

    def __init__(self, memory_store: MemoryStore):
        """Initialize preference tracker.

        Args:
            memory_store: Memory store for persistence
        """
        self.memory = memory_store

    async def record(
        self,
        category: str,
        key: str,
        value: Any,
        confidence: float = 0.8,
        source: PreferenceSource = PreferenceSource.EXPLICIT,
    ) -> Preference:
        """Record a user preference.

        Args:
            category: Preference category
            key: Preference key
            value: Preference value
            confidence: Confidence level (0-1)
            source: Source of preference

        Returns:
            The recorded Preference
        """
        pref = Preference(
            category=category,
            key=key,
            value=value,
            confidence=confidence,
            source=source,
            updated_at=datetime.now(),
        )

        # Check for existing preference
        existing = await self.get(category, key)

        # Merge with existing if present
        if existing:
            pref = self._merge_preferences(existing, pref)

        # Save to memory
        full_key = f"{category}:{key}"
        await self.memory.save(
            collection=self.COLLECTION,
            key=full_key,
            content=json.dumps(pref.to_dict()),
            metadata={
                "category": category,
                "key": key,
                "source": source.value,
                "confidence": confidence,
            },
            source="preferences",
        )

        return pref

    async def record_explicit(
        self,
        category: str,
        key: str,
        value: Any,
    ) -> Preference:
        """Record an explicit user preference (high confidence).

        Args:
            category: Preference category
            key: Preference key
            value: Preference value

        Returns:
            The recorded Preference
        """
        return await self.record(
            category=category,
            key=key,
            value=value,
            confidence=0.95,
            source=PreferenceSource.EXPLICIT,
        )

    async def record_inferred(
        self,
        category: str,
        key: str,
        value: Any,
        confidence: float = 0.6,
    ) -> Preference:
        """Record an inferred preference (variable confidence).

        Args:
            category: Preference category
            key: Preference key
            value: Preference value
            confidence: How confident we are in this inference

        Returns:
            The recorded Preference
        """
        return await self.record(
            category=category,
            key=key,
            value=value,
            confidence=confidence,
            source=PreferenceSource.INFERRED,
        )

    async def get(self, category: str, key: str) -> Preference | None:
        """Get a specific preference.

        Args:
            category: Preference category
            key: Preference key

        Returns:
            Preference if found, None otherwise
        """
        full_key = f"{category}:{key}"
        record = await self.memory.get(self.COLLECTION, full_key)

        if record:
            try:
                data = json.loads(record.content)
                return Preference.from_dict(data)
            except (json.JSONDecodeError, KeyError):
                pass

        return None

    async def get_value(
        self,
        category: str,
        key: str,
        default: Any = None,
    ) -> Any:
        """Get a preference value with optional default.

        Args:
            category: Preference category
            key: Preference key
            default: Default value if not found

        Returns:
            Preference value or default
        """
        pref = await self.get(category, key)
        if pref:
            return pref.value

        # Check known preferences for default
        full_key = f"{category}:{key}"
        if full_key in self.KNOWN_PREFERENCES:
            return self.KNOWN_PREFERENCES[full_key].get("default", default)

        return default

    async def get_by_category(self, category: str) -> dict[str, Preference]:
        """Get all preferences in a category.

        Args:
            category: Category to filter by

        Returns:
            Dict of key -> Preference
        """
        preferences = {}

        async for record in self.memory.list(
            self.COLLECTION,
            filter={"category": category},
        ):
            try:
                data = json.loads(record.content)
                pref = Preference.from_dict(data)
                preferences[pref.key] = pref
            except (json.JSONDecodeError, KeyError):
                continue

        return preferences

    async def get_all(self) -> dict[str, Preference]:
        """Get all preferences.

        Returns:
            Dict of "category:key" -> Preference
        """
        preferences = {}

        async for record in self.memory.list(self.COLLECTION):
            try:
                data = json.loads(record.content)
                pref = Preference.from_dict(data)
                full_key = f"{pref.category}:{pref.key}"
                preferences[full_key] = pref
            except (json.JSONDecodeError, KeyError):
                continue

        return preferences

    async def get_for_prompt(self) -> dict[str, Any]:
        """Get preferences formatted for system prompt inclusion.

        Returns high-confidence preferences as a simple dict.
        """
        all_prefs = await self.get_all()

        # Only include preferences above confidence threshold
        result = {}
        for full_key, pref in all_prefs.items():
            if pref.confidence >= 0.5:
                result[full_key] = pref.value

        return result

    async def delete(self, category: str, key: str) -> bool:
        """Delete a preference.

        Args:
            category: Preference category
            key: Preference key

        Returns:
            True if deleted, False if not found
        """
        full_key = f"{category}:{key}"
        return await self.memory.delete(self.COLLECTION, full_key)

    def _merge_preferences(
        self,
        existing: Preference,
        new: Preference,
    ) -> Preference:
        """Merge two preferences, handling confidence.

        Explicit preferences always win over inferred.
        Higher confidence wins for same source.
        """
        # Explicit always wins
        if new.source == PreferenceSource.EXPLICIT:
            return new

        if existing.source == PreferenceSource.EXPLICIT:
            # Only update if new is also explicit with same/higher confidence
            if new.source == PreferenceSource.EXPLICIT and new.confidence >= existing.confidence:
                return new
            return existing

        # Both inferred - use higher confidence or newer if equal
        if new.confidence >= existing.confidence:
            return new

        return existing


class PreferenceExtractor:
    """Extract preferences from user messages.

    Uses pattern matching to identify explicit preference statements.
    """

    # Patterns for extracting preferences
    EXTRACTION_PATTERNS = [
        # Verbosity preferences
        {
            "pattern": r"(keep|make|be) (it )?(brief|short|concise)",
            "category": "communication",
            "key": "verbosity",
            "value": "minimal",
        },
        {
            "pattern": r"(more|give me) (details?|explanation)",
            "category": "communication",
            "key": "verbosity",
            "value": "detailed",
        },
        # Formality preferences
        {
            "pattern": r"(be|stay|keep it) (casual|informal)",
            "category": "communication",
            "key": "formality",
            "value": "casual",
        },
        {
            "pattern": r"(be|stay|keep it) (more )?(formal|professional)",
            "category": "communication",
            "key": "formality",
            "value": "formal",
        },
        # Code style preferences
        {
            "pattern": r"(i )?(prefer|like|use) (python|javascript|typescript|rust|go)",
            "category": "coding",
            "key": "language",
            "value_group": 3,  # Extract from regex group
        },
        {
            "pattern": r"(add|include|write) (comments|documentation)",
            "category": "coding",
            "key": "comments",
            "value": True,
        },
        {
            "pattern": r"(no|skip|omit) (comments|documentation)",
            "category": "coding",
            "key": "comments",
            "value": False,
        },
        # Workflow preferences
        {
            "pattern": r"(always )?ask (me )?(before|for confirmation)",
            "category": "workflow",
            "key": "confirmations",
            "value": True,
        },
        {
            "pattern": r"(don'?t|no need to) ask",
            "category": "workflow",
            "key": "confirmations",
            "value": False,
        },
    ]

    def extract_from_message(self, message: str) -> list[tuple[str, str, Any]]:
        """Extract preferences from a message.

        Args:
            message: User message text

        Returns:
            List of (category, key, value) tuples
        """
        import re

        results = []
        message_lower = message.lower()

        for pattern_def in self.EXTRACTION_PATTERNS:
            match = re.search(pattern_def["pattern"], message_lower)
            if match:
                category = pattern_def["category"]
                key = pattern_def["key"]

                # Get value - either static or from regex group
                if "value_group" in pattern_def:
                    value = match.group(pattern_def["value_group"])
                else:
                    value = pattern_def["value"]

                results.append((category, key, value))

        return results
