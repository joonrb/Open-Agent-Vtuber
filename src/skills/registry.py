"""Skill registry for managing and discovering skills.

Handles:
- Skill registration and lookup
- Function resolution for tool calls
- OpenAI tool schema generation
"""

from __future__ import annotations

from typing import Any

from .base import Skill, SkillFunction, BaseSkill


class SkillRegistry:
    """Central registry for all available skills.

    Manages skill registration, lookup, and schema generation
    for LLM tool calling.
    """

    def __init__(self):
        self._skills: dict[str, Skill] = {}
        self._function_index: dict[str, tuple[str, SkillFunction]] = {}

    def register(self, skill: Skill | BaseSkill) -> None:
        """Register a skill.

        Args:
            skill: Skill or BaseSkill instance to register
        """
        if isinstance(skill, BaseSkill):
            skill = skill.to_skill()

        self._skills[skill.name] = skill

        # Index functions for fast lookup
        for func_name, func in skill.functions.items():
            # Store with skill prefix for namespacing
            full_name = f"{skill.name}.{func_name}"
            self._function_index[full_name] = (skill.name, func)
            # Also store without prefix for simple lookup
            self._function_index[func_name] = (skill.name, func)

    def unregister(self, skill_name: str) -> bool:
        """Unregister a skill.

        Args:
            skill_name: Name of skill to remove

        Returns:
            True if skill was removed, False if not found
        """
        if skill_name not in self._skills:
            return False

        skill = self._skills.pop(skill_name)

        # Remove from function index
        for func_name in skill.functions:
            full_name = f"{skill_name}.{func_name}"
            self._function_index.pop(full_name, None)
            # Only remove short name if it points to this skill
            if func_name in self._function_index:
                if self._function_index[func_name][0] == skill_name:
                    del self._function_index[func_name]

        return True

    def get_skill(self, name: str) -> Skill | None:
        """Get a skill by name."""
        return self._skills.get(name)

    def get_function(self, name: str) -> SkillFunction | None:
        """Get a function by name.

        Supports both:
        - Full name: "skill_name.function_name"
        - Short name: "function_name"
        """
        if name in self._function_index:
            return self._function_index[name][1]
        return None

    def list_skills(self) -> list[str]:
        """Get list of registered skill names."""
        return list(self._skills.keys())

    def list_functions(self) -> list[str]:
        """Get list of all function names (with skill prefix)."""
        return [
            f"{skill_name}.{func_name}"
            for skill_name, skill in self._skills.items()
            for func_name in skill.functions
        ]

    def get_openai_tools(
        self,
        skills: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Get all functions in OpenAI tool format.

        Args:
            skills: Optional list of skill names to include (None = all)

        Returns:
            List of OpenAI tool definitions
        """
        tools = []

        for skill_name, skill in self._skills.items():
            if skills is not None and skill_name not in skills:
                continue

            for func in skill.functions.values():
                schema = func.to_openai_schema()
                # Prefix function name with skill name for uniqueness
                schema["function"]["name"] = f"{skill_name}.{func.name}"
                tools.append(schema)

        return tools

    def describe(self) -> str:
        """Get human-readable description of all skills."""
        lines = ["Available Skills:", ""]

        for skill_name, skill in self._skills.items():
            lines.append(f"## {skill_name}")
            lines.append(f"   {skill.description}")
            lines.append("")

            for func_name, func in skill.functions.items():
                params = ", ".join(
                    f"{p.name}: {p.type.value}"
                    for p in func.parameters
                )
                lines.append(f"   - {func_name}({params})")
                if func.description:
                    lines.append(f"     {func.description}")
            lines.append("")

        return "\n".join(lines)
