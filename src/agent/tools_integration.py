"""Integration between skills system and agent loop.

Bridges the SkillRegistry/Executor with the AgentLoop's tool interface.
"""

from __future__ import annotations

from typing import Any

from providers.base import ToolDefinition
from skills import SkillRegistry, SkillExecutor, SecurityConfig


def skills_to_tools(registry: SkillRegistry) -> list[ToolDefinition]:
    """Convert registered skills to ToolDefinition list for the agent loop.

    Args:
        registry: SkillRegistry with registered skills

    Returns:
        List of ToolDefinition objects
    """
    tools = []

    for skill_name, skill in registry._skills.items():
        for func_name, func in skill.functions.items():
            # Build parameter properties
            properties = {}
            required = []

            for param in func.parameters:
                prop: dict[str, Any] = {"type": param.type.value}

                if param.description:
                    prop["description"] = param.description

                if param.enum:
                    prop["enum"] = param.enum

                properties[param.name] = prop

                if param.required and param.default is None:
                    required.append(param.name)

            # Create ToolDefinition with namespaced name
            full_name = f"{skill_name}.{func_name}"
            tool = ToolDefinition(
                name=full_name,
                description=func.description,
                parameters={
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            )
            tools.append(tool)

    return tools


def create_tool_executor(
    registry: SkillRegistry,
    security: SecurityConfig | None = None,
):
    """Create a tool executor function for the agent loop.

    Args:
        registry: SkillRegistry with registered skills
        security: Optional security configuration

    Returns:
        Async function that executes tools by name
    """
    executor = SkillExecutor(registry, security)

    async def execute_tool(name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool and return the result."""
        result = await executor.execute(name, arguments)

        if result.success:
            return result.output
        else:
            return f"Error: {result.error}"

    return execute_tool


class SkillsIntegration:
    """Helper class to integrate skills with the agent loop.

    Usage:
        registry = SkillRegistry()
        registry.register(FileSystemSkill(workspace=Path(".")))
        registry.register(ShellSkill())

        integration = SkillsIntegration(registry)

        loop = AgentLoopBuilder()
            .with_provider(provider)
            .with_bus(bus)
            .with_tools(integration.tools)
            .with_tool_executor(integration.executor)
            .build()
    """

    def __init__(
        self,
        registry: SkillRegistry,
        security: SecurityConfig | None = None,
    ):
        """Initialize skills integration.

        Args:
            registry: SkillRegistry with registered skills
            security: Optional security configuration
        """
        self.registry = registry
        self.security = security or SecurityConfig()
        self._executor = SkillExecutor(registry, self.security)

    @property
    def tools(self) -> list[ToolDefinition]:
        """Get tools for agent loop."""
        return skills_to_tools(self.registry)

    @property
    def executor(self):
        """Get tool executor function for agent loop."""
        return create_tool_executor(self.registry, self.security)

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool directly."""
        result = await self._executor.execute(name, arguments)
        return result.output if result.success else f"Error: {result.error}"


def setup_default_skills(
    workspace,
    memory=None,
) -> SkillRegistry:
    """Set up a registry with default built-in skills.

    Args:
        workspace: Workspace path for file operations
        memory: Optional SemanticMemory instance

    Returns:
        Configured SkillRegistry
    """
    from pathlib import Path
    from skills import (
        SkillRegistry,
        FileSystemSkill,
        ShellSkill,
        WebSkill,
        MemorySkill,
    )

    registry = SkillRegistry()

    # File system skill
    registry.register(FileSystemSkill(workspace=Path(workspace)))

    # Shell skill with workspace
    registry.register(ShellSkill(workspace=Path(workspace)))

    # Web skill
    registry.register(WebSkill())

    # Memory skill (if memory provided)
    if memory:
        mem_skill = MemorySkill(memory)
        registry.register(mem_skill)

    return registry
