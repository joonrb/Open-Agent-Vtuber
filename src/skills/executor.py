"""Skill executor with sandboxing and safety checks.

Inspired by Nanobot's security patterns.

Handles:
- Parameter validation
- Timeout enforcement
- Security constraints
- Error handling
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import SkillFunction
from .registry import SkillRegistry

logger = logging.getLogger(__name__)


@dataclass
class SecurityConfig:
    """Security configuration for skill execution."""
    # File system restrictions
    allowed_paths: list[Path] = field(default_factory=list)
    restricted_paths: list[Path] = field(default_factory=lambda: [
        Path("/etc"),
        Path("/var"),
        Path("/usr"),
        Path("/bin"),
        Path("/sbin"),
    ])

    # Command blocking (for shell skills)
    blocked_commands: list[str] = field(default_factory=lambda: [
        r"\brm\s+-[rf]{1,2}\b",
        r"\bdel\s+/[fq]\b",
        r"\b(format|mkfs|diskpart)\b",
        r"\bdd\s+if=",
        r"\b(shutdown|reboot|poweroff)\b",
        r"\bchmod\s+777\b",
        r"\bchown\s+-R\b",
        r">\s*/dev/",
        r"\|\s*sh\b",
        r"curl.*\|\s*(ba)?sh",
    ])

    # Execution limits
    timeout_seconds: float = 30.0
    max_output_length: int = 50000


@dataclass
class ExecutionResult:
    """Result of skill execution."""
    success: bool
    output: str
    error: str | None = None
    duration_ms: float = 0.0
    function_name: str = ""


class SkillExecutor:
    """Executes skill functions with safety checks.

    Features:
    - Parameter validation against schemas
    - Timeout enforcement
    - Path and command blocking
    - Error handling and logging
    """

    def __init__(
        self,
        registry: SkillRegistry,
        security: SecurityConfig | None = None,
    ):
        self.registry = registry
        self.security = security or SecurityConfig()

    async def execute(
        self,
        function_name: str,
        parameters: dict[str, Any],
    ) -> ExecutionResult:
        """Execute a skill function.

        Args:
            function_name: Name of function to execute
            parameters: Function parameters

        Returns:
            ExecutionResult with output or error
        """
        start_time = time.perf_counter()

        # Look up function
        func = self.registry.get_function(function_name)
        if func is None:
            return ExecutionResult(
                success=False,
                output="",
                error=f"Unknown function: {function_name}",
                function_name=function_name,
            )

        # Validate parameters
        validation_errors = self._validate_parameters(func, parameters)
        if validation_errors:
            return ExecutionResult(
                success=False,
                output="",
                error=f"Parameter validation failed: {'; '.join(validation_errors)}",
                function_name=function_name,
            )

        # Security checks
        security_error = self._check_security(func, parameters)
        if security_error:
            return ExecutionResult(
                success=False,
                output="",
                error=f"Security check failed: {security_error}",
                function_name=function_name,
            )

        # Execute with timeout
        try:
            output = await asyncio.wait_for(
                func.handler(**parameters),
                timeout=self.security.timeout_seconds,
            )

            # Truncate if needed
            if len(output) > self.security.max_output_length:
                output = output[:self.security.max_output_length] + "\n... (truncated)"

            duration = (time.perf_counter() - start_time) * 1000

            return ExecutionResult(
                success=True,
                output=output,
                duration_ms=duration,
                function_name=function_name,
            )

        except asyncio.TimeoutError:
            duration = (time.perf_counter() - start_time) * 1000
            return ExecutionResult(
                success=False,
                output="",
                error=f"Execution timed out after {self.security.timeout_seconds}s",
                duration_ms=duration,
                function_name=function_name,
            )

        except Exception as e:
            duration = (time.perf_counter() - start_time) * 1000
            logger.exception(f"Error executing {function_name}")
            return ExecutionResult(
                success=False,
                output="",
                error=f"{type(e).__name__}: {str(e)}",
                duration_ms=duration,
                function_name=function_name,
            )

    def _validate_parameters(
        self,
        func: SkillFunction,
        parameters: dict[str, Any],
    ) -> list[str]:
        """Validate parameters against function schema."""
        errors = []

        # Check required parameters
        for param in func.parameters:
            if param.required and param.name not in parameters:
                if param.default is None:
                    errors.append(f"Missing required parameter: {param.name}")

        # Type checking
        for name, value in parameters.items():
            # Find parameter schema
            param_schema = next(
                (p for p in func.parameters if p.name == name),
                None
            )

            if param_schema is None:
                # Unknown parameter - could be lenient or strict
                continue

            # Type validation
            expected_type = param_schema.type.value
            if expected_type == "string" and not isinstance(value, str):
                errors.append(f"{name} should be string, got {type(value).__name__}")
            elif expected_type == "integer" and not isinstance(value, int):
                errors.append(f"{name} should be integer, got {type(value).__name__}")
            elif expected_type == "number" and not isinstance(value, (int, float)):
                errors.append(f"{name} should be number, got {type(value).__name__}")
            elif expected_type == "boolean" and not isinstance(value, bool):
                errors.append(f"{name} should be boolean, got {type(value).__name__}")
            elif expected_type == "array" and not isinstance(value, list):
                errors.append(f"{name} should be array, got {type(value).__name__}")
            elif expected_type == "object" and not isinstance(value, dict):
                errors.append(f"{name} should be object, got {type(value).__name__}")

            # Range validation
            if param_schema.min_value is not None and isinstance(value, (int, float)):
                if value < param_schema.min_value:
                    errors.append(f"{name} must be >= {param_schema.min_value}")

            if param_schema.max_value is not None and isinstance(value, (int, float)):
                if value > param_schema.max_value:
                    errors.append(f"{name} must be <= {param_schema.max_value}")

            # Length validation
            if param_schema.min_length is not None and isinstance(value, str):
                if len(value) < param_schema.min_length:
                    errors.append(f"{name} must be at least {param_schema.min_length} chars")

            if param_schema.max_length is not None and isinstance(value, str):
                if len(value) > param_schema.max_length:
                    errors.append(f"{name} must be at most {param_schema.max_length} chars")

            # Enum validation
            if param_schema.enum is not None:
                if value not in param_schema.enum:
                    errors.append(f"{name} must be one of {param_schema.enum}")

        return errors

    def _check_security(
        self,
        func: SkillFunction,
        parameters: dict[str, Any],
    ) -> str | None:
        """Check security constraints.

        Returns error message if check fails, None if OK.
        """
        # Check for blocked commands in string parameters
        for name, value in parameters.items():
            if isinstance(value, str):
                for pattern in self.security.blocked_commands:
                    if re.search(pattern, value, re.IGNORECASE):
                        return f"Blocked command pattern detected in {name}"

        # Check path parameters
        for name, value in parameters.items():
            if isinstance(value, str):
                # Check if it looks like a path
                if "/" in value or "\\" in value:
                    path = Path(value).resolve()

                    # Check restricted paths
                    for restricted in self.security.restricted_paths:
                        try:
                            path.relative_to(restricted)
                            return f"Path {value} is in restricted area: {restricted}"
                        except ValueError:
                            pass  # Not under this restricted path

                    # If allowed_paths is set, check whitelist
                    if self.security.allowed_paths:
                        allowed = False
                        for allowed_path in self.security.allowed_paths:
                            try:
                                path.relative_to(allowed_path)
                                allowed = True
                                break
                            except ValueError:
                                pass

                        if not allowed:
                            return f"Path {value} is not in allowed paths"

        return None

    async def execute_batch(
        self,
        calls: list[tuple[str, dict[str, Any]]],
    ) -> list[ExecutionResult]:
        """Execute multiple function calls in parallel.

        Args:
            calls: List of (function_name, parameters) tuples

        Returns:
            List of ExecutionResult in same order as input
        """
        tasks = [
            self.execute(func_name, params)
            for func_name, params in calls
        ]
        return await asyncio.gather(*tasks)
