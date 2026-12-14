"""Shell skill for executing system commands.

Provides controlled command execution with security restrictions.
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
from pathlib import Path

from ..base import BaseSkill, skill_function


class ShellSkill(BaseSkill):
    """Execute shell commands with security controls."""

    # Commands that are always blocked
    BLOCKED_PATTERNS = [
        r"\brm\s+-[rf]{1,2}\b",           # rm -rf
        r"\bdel\s+/[fq]\b",                # Windows del /f /q
        r"\b(format|mkfs|diskpart)\b",     # Format commands
        r"\bdd\s+if=",                     # dd (disk destroyer)
        r"\b(shutdown|reboot|poweroff)\b", # System control
        r">\s*/dev/",                       # Write to devices
        r"\|\s*sh\b",                       # Pipe to shell
        r"curl.*\|\s*(ba)?sh",              # Curl pipe to shell
        r"\bsudo\b",                        # Sudo
        r"\bchmod\s+777\b",                 # chmod 777
        r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;", # Fork bomb
    ]

    def __init__(
        self,
        workspace: Path | None = None,
        timeout: float = 30.0,
        allowed_commands: list[str] | None = None,
    ):
        """Initialize shell skill.

        Args:
            workspace: Working directory for commands
            timeout: Command timeout in seconds
            allowed_commands: Whitelist of allowed commands (None = allow all non-blocked)
        """
        self.workspace = Path(workspace or os.getcwd()).resolve()
        self.timeout = timeout
        self.allowed_commands = allowed_commands

    @property
    def name(self) -> str:
        return "shell"

    @property
    def description(self) -> str:
        return "Execute shell commands in a controlled environment"

    def _is_blocked(self, command: str) -> bool:
        """Check if command matches any blocked pattern."""
        for pattern in self.BLOCKED_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return True
        return False

    def _is_allowed(self, command: str) -> bool:
        """Check if command is in whitelist (if whitelist is set)."""
        if self.allowed_commands is None:
            return True

        # Extract base command
        try:
            parts = shlex.split(command)
            if not parts:
                return False
            base_cmd = parts[0]
        except ValueError:
            return False

        return base_cmd in self.allowed_commands

    @skill_function(description="Execute a shell command and return output")
    async def run(self, command: str) -> str:
        """Execute a shell command.

        Args:
            command: Shell command to execute

        Returns:
            Command output (stdout and stderr combined)
        """
        # Security checks
        if self._is_blocked(command):
            return f"Error: Command blocked for security: {command}"

        if not self._is_allowed(command):
            return f"Error: Command not in allowed list: {command}"

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=self.workspace,
            )

            try:
                stdout, _ = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.timeout,
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                return f"Error: Command timed out after {self.timeout}s"

            output = stdout.decode("utf-8", errors="replace")

            # Include exit code if non-zero
            if process.returncode != 0:
                output += f"\n[Exit code: {process.returncode}]"

            return output.strip() if output else "(no output)"

        except Exception as e:
            return f"Error executing command: {e}"

    @skill_function(description="Get the current working directory")
    async def pwd(self) -> str:
        """Get current working directory."""
        return str(self.workspace)

    @skill_function(description="List environment variables")
    async def env(self, filter: str = "") -> str:
        """List environment variables.

        Args:
            filter: Optional prefix filter

        Returns:
            Environment variables (filtered)
        """
        env_vars = []
        for key, value in sorted(os.environ.items()):
            if filter and not key.startswith(filter):
                continue
            # Mask sensitive values
            if any(s in key.lower() for s in ["key", "secret", "password", "token"]):
                value = "***"
            env_vars.append(f"{key}={value}")

        return "\n".join(env_vars) if env_vars else "(no matching variables)"

    @skill_function(description="Run a Python expression and return the result")
    async def python_eval(self, expression: str) -> str:
        """Evaluate a Python expression.

        Args:
            expression: Python expression to evaluate

        Returns:
            Result of evaluation
        """
        # Very limited safe builtins
        safe_builtins = {
            "abs": abs,
            "bool": bool,
            "float": float,
            "int": int,
            "len": len,
            "max": max,
            "min": min,
            "round": round,
            "str": str,
            "sum": sum,
            "range": range,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "sorted": sorted,
            "True": True,
            "False": False,
            "None": None,
        }

        try:
            result = eval(expression, {"__builtins__": safe_builtins}, {})
            return str(result)
        except Exception as e:
            return f"Error: {e}"
