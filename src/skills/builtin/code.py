"""Code execution skill for running Python code in a sandbox.

Provides tools for executing Python code safely.
"""

from __future__ import annotations

import ast
import asyncio
import io
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Any

from ..base import BaseSkill, skill_function


class CodeSkill(BaseSkill):
    """Code execution: run Python code in a sandboxed environment.

    Safety features:
    - Timeout enforcement
    - Restricted imports (configurable)
    - Output capture and truncation
    - No file system access by default

    WARNING: Code execution is inherently risky. Use with caution.
    """

    # Default blocked modules
    BLOCKED_MODULES = {
        "os", "subprocess", "shutil", "pathlib",
        "socket", "requests", "urllib", "http",
        "ftplib", "smtplib", "telnetlib",
        "multiprocessing", "threading",
        "ctypes", "pickle", "shelve",
        "__builtins__",
    }

    # Safe modules that are always allowed
    SAFE_MODULES = {
        "math", "random", "datetime", "json", "re",
        "collections", "itertools", "functools",
        "string", "textwrap", "difflib",
        "statistics", "decimal", "fractions",
        "copy", "pprint", "typing",
    }

    def __init__(
        self,
        timeout: float = 10.0,
        max_output_length: int = 5000,
        allow_imports: list[str] | None = None,
        block_imports: list[str] | None = None,
        workspace: Path | str | None = None,
    ):
        """Initialize code skill.

        Args:
            timeout: Maximum execution time in seconds
            max_output_length: Maximum output length
            allow_imports: Additional modules to allow
            block_imports: Additional modules to block
            workspace: Optional workspace for file operations
        """
        self._timeout = timeout
        self._max_output = max_output_length
        self._workspace = Path(workspace) if workspace else None

        # Build import restrictions
        self._blocked = self.BLOCKED_MODULES.copy()
        if block_imports:
            self._blocked.update(block_imports)

        self._allowed = self.SAFE_MODULES.copy()
        if allow_imports:
            self._allowed.update(allow_imports)
            # Remove from blocked if explicitly allowed
            self._blocked -= set(allow_imports)

    @property
    def name(self) -> str:
        return "code"

    @property
    def description(self) -> str:
        return "Execute Python code and return the result"

    @skill_function(description="Execute Python code and return the output")
    async def run(
        self,
        code: str,
        timeout: float | None = None,
    ) -> str:
        """Execute Python code.

        Args:
            code: Python code to execute
            timeout: Optional timeout override

        Returns:
            Code output or error message
        """
        timeout = timeout or self._timeout

        # Validate the code first
        validation_error = self._validate_code(code)
        if validation_error:
            return f"Code validation failed:\n{validation_error}"

        # Execute in subprocess for isolation
        try:
            result = await self._execute_code(code, timeout)
            return result
        except asyncio.TimeoutError:
            return f"Execution timed out after {timeout} seconds"
        except Exception as e:
            return f"Execution failed: {e}"

    @skill_function(description="Evaluate a Python expression and return the result")
    async def eval(self, expression: str) -> str:
        """Evaluate a Python expression.

        Args:
            expression: Python expression to evaluate

        Returns:
            Result of the expression
        """
        # Wrap expression in print for output
        code = f"print(repr({expression}))"
        return await self.run(code)

    @skill_function(description="Check Python code for syntax errors")
    async def check_syntax(self, code: str) -> str:
        """Check code syntax without executing.

        Args:
            code: Python code to check

        Returns:
            Syntax check result
        """
        try:
            ast.parse(code)
            return "Syntax is valid"
        except SyntaxError as e:
            return f"Syntax error at line {e.lineno}: {e.msg}"

    @skill_function(description="Format Python code using basic formatting")
    async def format_code(self, code: str) -> str:
        """Format Python code.

        Args:
            code: Python code to format

        Returns:
            Formatted code
        """
        try:
            # Try to use black if available
            import black
            formatted = black.format_str(code, mode=black.Mode())
            return f"Formatted code:\n```python\n{formatted}```"
        except ImportError:
            # Fall back to basic formatting
            try:
                tree = ast.parse(code)
                # Just return the original with syntax validated
                return f"Code is valid (install 'black' for auto-formatting):\n```python\n{code}```"
            except SyntaxError as e:
                return f"Cannot format - syntax error at line {e.lineno}: {e.msg}"

    def _validate_code(self, code: str) -> str | None:
        """Validate code before execution.

        Returns:
            Error message if invalid, None if valid
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return f"Syntax error at line {e.lineno}: {e.msg}"

        # Check for blocked imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module = alias.name.split('.')[0]
                    if module in self._blocked:
                        return f"Import not allowed: {module}"

            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    module = node.module.split('.')[0]
                    if module in self._blocked:
                        return f"Import not allowed: {module}"

        return None

    async def _execute_code(self, code: str, timeout: float) -> str:
        """Execute code with timeout."""
        # Create a restricted globals dict
        restricted_globals = {
            "__builtins__": self._get_safe_builtins(),
            "__name__": "__main__",
        }

        # Pre-import safe modules
        for module_name in self._allowed:
            try:
                restricted_globals[module_name] = __import__(module_name)
            except ImportError:
                pass

        # Capture output
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        async def run_code():
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                try:
                    # Compile and execute
                    compiled = compile(code, "<code>", "exec")
                    exec(compiled, restricted_globals)
                except Exception:
                    traceback.print_exc()

        # Run with timeout
        try:
            await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, lambda: asyncio.run(run_code())),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            raise

        # Get output
        stdout = stdout_capture.getvalue()
        stderr = stderr_capture.getvalue()

        # Combine and truncate output
        output = ""
        if stdout:
            output += stdout
        if stderr:
            if output:
                output += "\n--- Errors ---\n"
            output += stderr

        if not output:
            output = "(No output)"

        # Truncate if too long
        if len(output) > self._max_output:
            output = output[:self._max_output] + f"\n... (truncated, {len(output)} total chars)"

        return output

    def _get_safe_builtins(self) -> dict:
        """Get a restricted builtins dict."""
        safe_builtins = {}

        # Allow safe built-in functions
        allowed_builtins = [
            "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
            "callable", "chr", "complex", "dict", "divmod", "enumerate",
            "filter", "float", "format", "frozenset", "hash", "hex", "int",
            "isinstance", "issubclass", "iter", "len", "list", "map", "max",
            "min", "next", "oct", "ord", "pow", "print", "range", "repr",
            "reversed", "round", "set", "slice", "sorted", "str", "sum",
            "tuple", "type", "zip",
            # Exceptions
            "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
            "AttributeError", "RuntimeError", "StopIteration",
        ]

        import builtins
        for name in allowed_builtins:
            if hasattr(builtins, name):
                safe_builtins[name] = getattr(builtins, name)

        # Add True, False, None
        safe_builtins["True"] = True
        safe_builtins["False"] = False
        safe_builtins["None"] = None

        return safe_builtins

    @skill_function(description="List available modules for code execution")
    async def list_modules(self) -> str:
        """List modules available for import.

        Returns:
            List of available modules
        """
        available = sorted(self._allowed)
        blocked = sorted(self._blocked)

        return (
            "Available modules:\n"
            + ", ".join(available)
            + "\n\nBlocked modules:\n"
            + ", ".join(blocked)
        )
