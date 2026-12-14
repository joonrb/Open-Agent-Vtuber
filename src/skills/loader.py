"""SKILL.md file loader for declarative skill definitions.

Inspired by OpenClaw's skill loading pattern.

SKILL.md Format:
```markdown
# Skill Name

Description of what this skill does.

## Functions

### function_name
Description of this function.

**Parameters:**
- `param1` (string, required): Description
- `param2` (integer, default=10): Description with default

**Returns:** Description of return value
```
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import (
    Skill,
    SkillFunction,
    ParameterSchema,
    ParameterType,
)


@dataclass
class ParsedParameter:
    """Parsed parameter from markdown."""
    name: str
    type: str
    required: bool
    default: Any
    description: str


class SkillLoader:
    """Load skills from SKILL.md files."""

    TYPE_MAP = {
        "string": ParameterType.STRING,
        "str": ParameterType.STRING,
        "integer": ParameterType.INTEGER,
        "int": ParameterType.INTEGER,
        "number": ParameterType.NUMBER,
        "float": ParameterType.NUMBER,
        "boolean": ParameterType.BOOLEAN,
        "bool": ParameterType.BOOLEAN,
        "array": ParameterType.ARRAY,
        "list": ParameterType.ARRAY,
        "object": ParameterType.OBJECT,
        "dict": ParameterType.OBJECT,
    }

    def load_from_directory(self, path: Path) -> list[Skill]:
        """Load all SKILL.md files from a directory.

        Args:
            path: Directory to scan for SKILL.md files

        Returns:
            List of parsed Skill objects
        """
        skills = []

        if not path.exists():
            return skills

        # Look for SKILL.md in immediate subdirectories
        for skill_dir in path.iterdir():
            if skill_dir.is_dir():
                skill_file = skill_dir / "SKILL.md"
                if skill_file.exists():
                    skill = self.load_from_file(skill_file)
                    if skill:
                        skills.append(skill)

        # Also check for SKILL.md directly in path
        direct_file = path / "SKILL.md"
        if direct_file.exists():
            skill = self.load_from_file(direct_file)
            if skill:
                skills.append(skill)

        return skills

    def load_from_file(self, path: Path) -> Skill | None:
        """Load a skill from a SKILL.md file.

        Args:
            path: Path to SKILL.md file

        Returns:
            Parsed Skill or None if parsing fails
        """
        try:
            content = path.read_text()
            return self.parse(content, source_path=path)
        except Exception as e:
            print(f"Error loading skill from {path}: {e}")
            return None

    def parse(self, content: str, source_path: Path | None = None) -> Skill | None:
        """Parse SKILL.md content into a Skill.

        Args:
            content: Markdown content
            source_path: Optional path for context

        Returns:
            Parsed Skill or None if parsing fails
        """
        lines = content.strip().split("\n")
        if not lines:
            return None

        # Parse skill name from first heading
        skill_name = ""
        skill_description = ""
        current_section = "header"
        current_function: dict[str, Any] | None = None
        functions: list[dict[str, Any]] = []

        i = 0
        while i < len(lines):
            line = lines[i]

            # Main heading - skill name
            if line.startswith("# ") and not skill_name:
                skill_name = line[2:].strip()
                i += 1
                # Collect description until next heading
                desc_lines = []
                while i < len(lines) and not lines[i].startswith("#"):
                    desc_lines.append(lines[i])
                    i += 1
                skill_description = "\n".join(desc_lines).strip()
                continue

            # Functions section
            if line.startswith("## Functions"):
                current_section = "functions"
                i += 1
                continue

            # Function definition (### heading)
            if line.startswith("### ") and current_section == "functions":
                # Save previous function
                if current_function:
                    functions.append(current_function)

                func_name = line[4:].strip()
                current_function = {
                    "name": func_name,
                    "description": "",
                    "parameters": [],
                    "returns": "",
                }
                i += 1

                # Collect function description
                desc_lines = []
                while i < len(lines):
                    next_line = lines[i]
                    if next_line.startswith("#") or next_line.startswith("**"):
                        break
                    desc_lines.append(next_line)
                    i += 1
                current_function["description"] = "\n".join(desc_lines).strip()
                continue

            # Parameters section
            if line.startswith("**Parameters:**") and current_function:
                i += 1
                while i < len(lines):
                    param_line = lines[i]
                    if not param_line.startswith("- "):
                        break
                    param = self._parse_parameter(param_line)
                    if param:
                        current_function["parameters"].append(param)
                    i += 1
                continue

            # Returns section
            if line.startswith("**Returns:**") and current_function:
                returns_desc = line.replace("**Returns:**", "").strip()
                current_function["returns"] = returns_desc
                i += 1
                continue

            i += 1

        # Don't forget last function
        if current_function:
            functions.append(current_function)

        if not skill_name:
            return None

        # Build Skill object
        skill = Skill(
            name=self._to_snake_case(skill_name),
            description=skill_description,
        )

        for func_data in functions:
            parameters = []
            for param in func_data["parameters"]:
                param_type = self.TYPE_MAP.get(
                    param.type.lower(),
                    ParameterType.STRING
                )
                parameters.append(ParameterSchema(
                    name=param.name,
                    type=param_type,
                    description=param.description,
                    required=param.required,
                    default=param.default,
                ))

            # Note: For SKILL.md loaded skills, we need to bind a handler later
            # This creates a placeholder that requires implementation
            skill.functions[func_data["name"]] = SkillFunction(
                name=func_data["name"],
                description=func_data["description"],
                handler=self._create_placeholder_handler(func_data["name"]),
                parameters=parameters,
                returns_description=func_data.get("returns", ""),
            )

        return skill

    def _parse_parameter(self, line: str) -> ParsedParameter | None:
        """Parse a parameter line like:
        - `name` (type, required): Description
        - `name` (type, default=value): Description
        """
        # Pattern: - `name` (type, modifier): description
        pattern = r"^-\s+`(\w+)`\s*\(([^)]+)\):\s*(.*)$"
        match = re.match(pattern, line.strip())

        if not match:
            return None

        name = match.group(1)
        type_info = match.group(2)
        description = match.group(3)

        # Parse type info
        parts = [p.strip() for p in type_info.split(",")]
        param_type = parts[0] if parts else "string"
        required = True
        default = None

        for part in parts[1:]:
            if part == "required":
                required = True
            elif part == "optional":
                required = False
            elif part.startswith("default="):
                required = False
                default_str = part[8:]
                # Try to parse default value
                try:
                    default = eval(default_str)
                except:
                    default = default_str

        return ParsedParameter(
            name=name,
            type=param_type,
            required=required,
            default=default,
            description=description,
        )

    def _to_snake_case(self, name: str) -> str:
        """Convert a name to snake_case."""
        # Replace spaces and hyphens with underscores
        name = re.sub(r"[\s-]+", "_", name)
        # Insert underscore before uppercase letters
        name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
        return name.lower()

    def _create_placeholder_handler(self, func_name: str):
        """Create a placeholder async handler that raises NotImplementedError."""
        async def placeholder(**kwargs):
            raise NotImplementedError(
                f"Function '{func_name}' was loaded from SKILL.md but has no implementation. "
                "Bind a handler using skill.functions[name].handler = your_handler"
            )
        return placeholder
