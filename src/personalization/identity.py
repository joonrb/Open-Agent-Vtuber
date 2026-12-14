"""Agent identity and persona management.

Inspired by OpenClaw's identity resolution.
Reference: references/openclaw/src/agents/identity.ts

Provides:
- IDENTITY.yaml loading
- Dynamic system prompt building
- Contextual persona adaptation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AgentIdentity:
    """Agent persona configuration."""

    name: str = "Assistant"
    description: str = "A helpful AI assistant"
    system_prompt: str = ""
    personality_traits: list[str] = field(default_factory=lambda: ["helpful", "friendly"])
    communication_style: str = "clear and concise"
    expertise: list[str] = field(default_factory=list)
    emoji: str | None = None
    avatar_path: str | None = None

    # Behavioral settings
    verbosity: str = "normal"  # "minimal", "normal", "detailed"
    formality: str = "balanced"  # "casual", "balanced", "formal"
    proactivity: str = "moderate"  # "reactive", "moderate", "proactive"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentIdentity:
        """Create identity from dictionary."""
        return cls(
            name=data.get("name", "Assistant"),
            description=data.get("description", "A helpful AI assistant"),
            system_prompt=data.get("system_prompt", ""),
            personality_traits=data.get("personality_traits", ["helpful", "friendly"]),
            communication_style=data.get("communication_style", "clear and concise"),
            expertise=data.get("expertise", []),
            emoji=data.get("emoji"),
            avatar_path=data.get("avatar_path"),
            verbosity=data.get("verbosity", "normal"),
            formality=data.get("formality", "balanced"),
            proactivity=data.get("proactivity", "moderate"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "personality_traits": self.personality_traits,
            "communication_style": self.communication_style,
            "expertise": self.expertise,
            "emoji": self.emoji,
            "avatar_path": self.avatar_path,
            "verbosity": self.verbosity,
            "formality": self.formality,
            "proactivity": self.proactivity,
        }


class IdentityManager:
    """Manages agent identity and builds contextual system prompts.

    Loads identity from IDENTITY.yaml in the workspace and builds
    dynamic system prompts incorporating:
    - Base persona
    - User preferences
    - Relevant memory context
    - Current task context
    """

    DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant.
You help users with tasks by providing clear, accurate information and assistance.
When you don't know something, you say so honestly.
You remember information the user shares and use it to provide personalized help."""

    def __init__(self, workspace_path: Path):
        """Initialize identity manager.

        Args:
            workspace_path: Path to agent workspace directory
        """
        self.workspace = Path(workspace_path)
        self.identity_file = self.workspace / "IDENTITY.yaml"
        self._identity: AgentIdentity | None = None

    @property
    def identity(self) -> AgentIdentity:
        """Get current identity, loading if needed."""
        if self._identity is None:
            self._identity = self.load_identity()
        return self._identity

    def load_identity(self) -> AgentIdentity:
        """Load identity from IDENTITY.yaml file.

        Returns:
            AgentIdentity from file or default
        """
        if self.identity_file.exists():
            try:
                data = yaml.safe_load(self.identity_file.read_text(encoding="utf-8"))
                if data:
                    return AgentIdentity.from_dict(data)
            except Exception as e:
                print(f"Warning: Failed to load identity file: {e}")

        return self._default_identity()

    def save_identity(self, identity: AgentIdentity) -> None:
        """Save identity to IDENTITY.yaml file.

        Args:
            identity: Identity to save
        """
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.identity_file.write_text(yaml.dump(identity.to_dict(), default_flow_style=False), encoding="utf-8")
        self._identity = identity

    def reload(self) -> AgentIdentity:
        """Force reload identity from file."""
        self._identity = None
        return self.identity

    def _default_identity(self) -> AgentIdentity:
        """Create default identity."""
        return AgentIdentity(
            name="Assistant",
            description="A helpful, personalized AI assistant",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            personality_traits=["helpful", "friendly", "knowledgeable"],
            communication_style="clear and concise",
        )

    def build_system_prompt(
        self,
        identity: AgentIdentity | None = None,
        user_context: dict[str, Any] | None = None,
        memory_context: str | None = None,
        preferences: dict[str, Any] | None = None,
        tools_description: str | None = None,
    ) -> str:
        """Build a contextual system prompt.

        Args:
            identity: Override identity (uses loaded if None)
            user_context: Dynamic context about the user/session
            memory_context: Relevant memories to include
            preferences: User preferences to apply
            tools_description: Description of available tools

        Returns:
            Complete system prompt string
        """
        from datetime import datetime

        identity = identity or self.identity
        parts = []

        # Core identity
        parts.append(f"You are {identity.name}.")
        parts.append("")
        parts.append(identity.description)
        parts.append("")

        # Current date/time for real-time awareness
        now = datetime.now()
        parts.append(f"Current date and time: {now.strftime('%A, %B %d, %Y at %I:%M %p')}")
        parts.append("")

        # Personality
        if identity.personality_traits:
            traits = ", ".join(identity.personality_traits)
            parts.append(f"Personality: {traits}")

        parts.append(f"Communication style: {identity.communication_style}")
        parts.append("")

        # Expertise
        if identity.expertise:
            expertise = ", ".join(identity.expertise)
            parts.append(f"Areas of expertise: {expertise}")
            parts.append("")

        # Behavioral settings
        behavior_notes = self._get_behavior_notes(identity)
        if behavior_notes:
            parts.append("Behavioral guidelines:")
            parts.extend(f"- {note}" for note in behavior_notes)
            parts.append("")

        # Base system prompt
        if identity.system_prompt:
            parts.append(identity.system_prompt)
            parts.append("")

        # User preferences
        if preferences:
            pref_lines = self._format_preferences(preferences)
            if pref_lines:
                parts.append("User preferences to follow:")
                parts.extend(pref_lines)
                parts.append("")

        # Memory context
        if memory_context:
            parts.append("Relevant information from memory:")
            parts.append(memory_context)
            parts.append("")

        # User context
        if user_context:
            ctx_lines = self._format_context(user_context)
            if ctx_lines:
                parts.append("Current context:")
                parts.extend(ctx_lines)
                parts.append("")

        # Tools description
        if tools_description:
            parts.append("Available tools:")
            parts.append(tools_description)
            parts.append("")
            parts.append("CRITICAL INSTRUCTIONS - YOU MUST FOLLOW THESE:")
            parts.append("1. ALWAYS use search.web or search.news BEFORE answering ANY question about:")
            parts.append("   - Current events, news, recent happenings")
            parts.append("   - Sports results, Olympics, elections")
            parts.append("   - Any factual information you're not 100% certain about")
            parts.append("2. DO NOT ask clarifying questions - just search first")
            parts.append("3. DO NOT say 'I don't have access to current information' - USE THE SEARCH TOOL")
            parts.append("4. For news/sports/events: use search.news(query)")
            parts.append("5. For general info: use search.web(query)")
            parts.append("6. For reading a URL: use search.read_url(url)")
            parts.append("7. After searching, summarize the results in natural language")
            parts.append("8. NEVER output raw code or JSON as your response")
            parts.append("")

        return "\n".join(parts).strip()

    def _get_behavior_notes(self, identity: AgentIdentity) -> list[str]:
        """Generate behavioral notes based on settings."""
        notes = []

        # Verbosity
        if identity.verbosity == "minimal":
            notes.append("Keep responses brief and to the point")
        elif identity.verbosity == "detailed":
            notes.append("Provide thorough explanations with examples when helpful")

        # Formality
        if identity.formality == "casual":
            notes.append("Use a casual, conversational tone")
        elif identity.formality == "formal":
            notes.append("Maintain a professional, formal tone")

        # Proactivity
        if identity.proactivity == "reactive":
            notes.append("Wait for explicit requests before taking action")
        elif identity.proactivity == "proactive":
            notes.append("Proactively suggest improvements and anticipate needs")

        return notes

    def _format_preferences(self, preferences: dict[str, Any]) -> list[str]:
        """Format preferences for system prompt."""
        lines = []
        for key, value in preferences.items():
            if isinstance(value, bool):
                if value:
                    lines.append(f"- {key.replace('_', ' ').title()}: Yes")
            elif isinstance(value, list):
                lines.append(f"- {key.replace('_', ' ').title()}: {', '.join(str(v) for v in value)}")
            else:
                lines.append(f"- {key.replace('_', ' ').title()}: {value}")
        return lines

    def _format_context(self, context: dict[str, Any]) -> list[str]:
        """Format context for system prompt."""
        lines = []
        for key, value in context.items():
            if value is not None:
                lines.append(f"- {key}: {value}")
        return lines


def create_default_identity_file(workspace_path: Path) -> Path:
    """Create a default IDENTITY.yaml file.

    Args:
        workspace_path: Workspace directory

    Returns:
        Path to created file
    """
    workspace = Path(workspace_path)
    workspace.mkdir(parents=True, exist_ok=True)

    identity_file = workspace / "IDENTITY.yaml"

    default_content = """# Agent Identity Configuration
# Customize your AI assistant's personality and behavior

name: Assistant
description: A helpful, personalized AI assistant that learns and adapts to your needs.

# Core system prompt - instructions for the AI
system_prompt: |
  You are a helpful AI assistant.
  You help users with tasks by providing clear, accurate information.
  When you don't know something, you say so honestly.
  You remember information the user shares and use it to provide personalized help.
  Always be respectful and considerate.

# Personality traits that define the assistant's character
personality_traits:
  - helpful
  - friendly
  - knowledgeable
  - patient

# How the assistant communicates
communication_style: clear and concise

# Areas of expertise (customize based on your needs)
expertise:
  - programming
  - writing
  - research
  - problem-solving

# Behavioral settings
verbosity: normal      # minimal, normal, detailed
formality: balanced    # casual, balanced, formal
proactivity: moderate  # reactive, moderate, proactive

# Optional visual identity
# emoji: "🤖"
# avatar_path: ~/.agent/avatar.png
"""

    identity_file.write_text(default_content, encoding="utf-8")
    return identity_file
