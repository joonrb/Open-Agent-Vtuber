"""Skills/Tools system for agent capabilities.

Provides:
- Skill base classes and decorators
- Registry for skill management
- Executor with sandboxing
- SKILL.md file loader
- Built-in skills
"""

from .base import (
    BaseSkill,
    Skill,
    SkillFunction,
    ParameterSchema,
    ParameterType,
    skill_function,
)
from .registry import SkillRegistry
from .executor import SkillExecutor, SecurityConfig, ExecutionResult
from .loader import SkillLoader
from .builtin import (
    FileSystemSkill,
    ShellSkill,
    WebSkill,
    MemorySkill,
)

__all__ = [
    # Base classes
    "BaseSkill",
    "Skill",
    "SkillFunction",
    "ParameterSchema",
    "ParameterType",
    "skill_function",
    # Registry and execution
    "SkillRegistry",
    "SkillExecutor",
    "SecurityConfig",
    "ExecutionResult",
    # Loader
    "SkillLoader",
    # Built-in skills
    "FileSystemSkill",
    "ShellSkill",
    "WebSkill",
    "MemorySkill",
]
