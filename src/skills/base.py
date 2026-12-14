"""Skill/Tool base classes and decorators.

Inspired by:
- Semantic Kernel's function decorators
- Nanobot's Tool base class
- OpenClaw's skill loading

Skills are capabilities the agent can use to interact with the world.
"""

from __future__ import annotations

import functools
import inspect
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Awaitable, get_type_hints


class ParameterType(str, Enum):
    """JSON Schema parameter types."""
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


@dataclass
class ParameterSchema:
    """Schema for a skill parameter."""
    name: str
    type: ParameterType
    description: str = ""
    required: bool = True
    default: Any = None
    enum: list[Any] | None = None
    min_value: float | None = None
    max_value: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    items_type: ParameterType | None = None  # For arrays


@dataclass
class SkillFunction:
    """A single function within a skill."""
    name: str
    description: str
    handler: Callable[..., Awaitable[str]]
    parameters: list[ParameterSchema] = field(default_factory=list)
    returns_description: str = ""

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert to OpenAI function calling format."""
        properties = {}
        required = []

        for param in self.parameters:
            prop: dict[str, Any] = {"type": param.type.value}

            if param.description:
                prop["description"] = param.description

            if param.enum:
                prop["enum"] = param.enum

            if param.type == ParameterType.INTEGER or param.type == ParameterType.NUMBER:
                if param.min_value is not None:
                    prop["minimum"] = param.min_value
                if param.max_value is not None:
                    prop["maximum"] = param.max_value

            if param.type == ParameterType.STRING:
                if param.min_length is not None:
                    prop["minLength"] = param.min_length
                if param.max_length is not None:
                    prop["maxLength"] = param.max_length

            if param.type == ParameterType.ARRAY and param.items_type:
                prop["items"] = {"type": param.items_type.value}

            properties[param.name] = prop

            if param.required and param.default is None:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


@dataclass
class Skill:
    """A collection of related functions (skill/plugin)."""
    name: str
    description: str
    functions: dict[str, SkillFunction] = field(default_factory=dict)
    version: str = "1.0.0"
    author: str = ""

    def add_function(self, func: SkillFunction) -> None:
        """Add a function to this skill."""
        self.functions[func.name] = func

    def get_function(self, name: str) -> SkillFunction | None:
        """Get a function by name."""
        return self.functions.get(name)

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Convert all functions to OpenAI tool format."""
        return [f.to_openai_schema() for f in self.functions.values()]


# Type mapping for automatic schema generation
PYTHON_TYPE_MAP: dict[type, ParameterType] = {
    str: ParameterType.STRING,
    int: ParameterType.INTEGER,
    float: ParameterType.NUMBER,
    bool: ParameterType.BOOLEAN,
    list: ParameterType.ARRAY,
    dict: ParameterType.OBJECT,
}


def skill_function(
    name: str | None = None,
    description: str = "",
    parameters: list[ParameterSchema] | None = None,
) -> Callable:
    """Decorator to mark a method as a skill function.

    Args:
        name: Function name (defaults to method name)
        description: Description of what the function does
        parameters: Explicit parameter schemas (auto-generated if not provided)

    Usage:
        class MySkill(BaseSkill):
            @skill_function(description="Search the web")
            async def search(self, query: str) -> str:
                ...
    """
    def decorator(func: Callable) -> Callable:
        # Store metadata on the function
        func._skill_function = True
        func._skill_name = name or func.__name__
        func._skill_description = description or func.__doc__ or ""
        func._skill_parameters = parameters

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            return await func(*args, **kwargs)

        # Copy metadata to wrapper
        wrapper._skill_function = func._skill_function
        wrapper._skill_name = func._skill_name
        wrapper._skill_description = func._skill_description
        wrapper._skill_parameters = func._skill_parameters

        return wrapper

    return decorator


class BaseSkill(ABC):
    """Base class for skills.

    Subclasses should:
    1. Define name and description properties
    2. Use @skill_function decorator on methods
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Skill name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Skill description."""
        pass

    @property
    def version(self) -> str:
        """Skill version."""
        return "1.0.0"

    def get_functions(self) -> list[SkillFunction]:
        """Get all skill functions from decorated methods."""
        functions = []

        for method_name in dir(self):
            method = getattr(self, method_name)
            if callable(method) and hasattr(method, "_skill_function") and method._skill_function:
                func = self._method_to_function(method)
                functions.append(func)

        return functions

    def _method_to_function(self, method: Callable) -> SkillFunction:
        """Convert a decorated method to a SkillFunction."""
        name = method._skill_name
        description = method._skill_description

        # Use explicit parameters or auto-generate
        if method._skill_parameters:
            parameters = method._skill_parameters
        else:
            parameters = self._auto_generate_parameters(method)

        return SkillFunction(
            name=name,
            description=description,
            handler=method,
            parameters=parameters,
        )

    def _auto_generate_parameters(self, method: Callable) -> list[ParameterSchema]:
        """Auto-generate parameter schemas from type hints."""
        parameters = []
        sig = inspect.signature(method)
        hints = get_type_hints(method) if hasattr(method, "__annotations__") else {}

        for param_name, param in sig.parameters.items():
            # Skip self and *args, **kwargs
            if param_name == "self":
                continue
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue

            # Determine type
            param_type = hints.get(param_name, str)
            schema_type = PYTHON_TYPE_MAP.get(param_type, ParameterType.STRING)

            # Check if required (no default)
            required = param.default == inspect.Parameter.empty
            default = None if required else param.default

            parameters.append(ParameterSchema(
                name=param_name,
                type=schema_type,
                required=required,
                default=default,
            ))

        return parameters

    def to_skill(self) -> Skill:
        """Convert this instance to a Skill object."""
        skill = Skill(
            name=self.name,
            description=self.description,
            version=self.version,
        )

        for func in self.get_functions():
            skill.add_function(func)

        return skill
