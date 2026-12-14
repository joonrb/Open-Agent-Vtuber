"""Personalization system for the agent.

Provides:
- Identity management (IDENTITY.yaml)
- User preference tracking
- Memory promotion rules
- Conversation analysis
"""

from .identity import (
    AgentIdentity,
    IdentityManager,
    create_default_identity_file,
)
from .preferences import (
    Preference,
    PreferenceSource,
    PreferenceCategory,
    PreferenceTracker,
    PreferenceExtractor,
)
from .promotion import (
    MemoryCandidate,
    PromotionTarget,
    PromotionRule,
    MemoryPromoter,
    ConversationAnalyzer,
)

__all__ = [
    # Identity
    "AgentIdentity",
    "IdentityManager",
    "create_default_identity_file",
    # Preferences
    "Preference",
    "PreferenceSource",
    "PreferenceCategory",
    "PreferenceTracker",
    "PreferenceExtractor",
    # Memory promotion
    "MemoryCandidate",
    "PromotionTarget",
    "PromotionRule",
    "MemoryPromoter",
    "ConversationAnalyzer",
]
