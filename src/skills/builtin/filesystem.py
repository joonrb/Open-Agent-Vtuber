"""File system skill for reading and writing files.

Provides sandboxed file operations within allowed directories.
"""

from __future__ import annotations

import os
from pathlib import Path

from ..base import BaseSkill, skill_function


class FileSystemSkill(BaseSkill):
    """File system operations with sandboxing."""

    def __init__(self, workspace: Path | None = None):
        """Initialize with optional workspace restriction.

        Args:
            workspace: Root directory for file operations.
                      If None, uses current working directory.
        """
        self.workspace = Path(workspace or os.getcwd()).resolve()

    @property
    def name(self) -> str:
        return "filesystem"

    @property
    def description(self) -> str:
        return "Read and write files within the workspace"

    def _resolve_path(self, path: str) -> Path:
        """Resolve a path relative to workspace and validate it."""
        resolved = (self.workspace / path).resolve()

        # Security: ensure path is within workspace
        try:
            resolved.relative_to(self.workspace)
        except ValueError:
            raise PermissionError(
                f"Path '{path}' is outside workspace '{self.workspace}'"
            )

        return resolved

    @skill_function(description="Read the contents of a file")
    async def read_file(self, path: str) -> str:
        """Read file contents.

        Args:
            path: Path to file (relative to workspace)

        Returns:
            File contents as string
        """
        resolved = self._resolve_path(path)

        if not resolved.exists():
            return f"Error: File not found: {path}"

        if not resolved.is_file():
            return f"Error: Not a file: {path}"

        try:
            content = resolved.read_text()
            return content
        except Exception as e:
            return f"Error reading file: {e}"

    @skill_function(description="Write content to a file")
    async def write_file(self, path: str, content: str) -> str:
        """Write content to a file.

        Args:
            path: Path to file (relative to workspace)
            content: Content to write

        Returns:
            Success message or error
        """
        resolved = self._resolve_path(path)

        try:
            # Create parent directories if needed
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content)
            return f"Successfully wrote {len(content)} bytes to {path}"
        except Exception as e:
            return f"Error writing file: {e}"

    @skill_function(description="Append content to a file")
    async def append_file(self, path: str, content: str) -> str:
        """Append content to a file.

        Args:
            path: Path to file (relative to workspace)
            content: Content to append

        Returns:
            Success message or error
        """
        resolved = self._resolve_path(path)

        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            with open(resolved, "a") as f:
                f.write(content)
            return f"Successfully appended {len(content)} bytes to {path}"
        except Exception as e:
            return f"Error appending to file: {e}"

    @skill_function(description="List files in a directory")
    async def list_directory(self, path: str = ".") -> str:
        """List files and directories.

        Args:
            path: Directory path (relative to workspace)

        Returns:
            Formatted directory listing
        """
        resolved = self._resolve_path(path)

        if not resolved.exists():
            return f"Error: Directory not found: {path}"

        if not resolved.is_dir():
            return f"Error: Not a directory: {path}"

        try:
            entries = []
            for entry in sorted(resolved.iterdir()):
                if entry.is_dir():
                    entries.append(f"[DIR]  {entry.name}/")
                else:
                    size = entry.stat().st_size
                    entries.append(f"[FILE] {entry.name} ({size} bytes)")

            if not entries:
                return f"Directory '{path}' is empty"

            return "\n".join(entries)
        except Exception as e:
            return f"Error listing directory: {e}"

    @skill_function(description="Check if a file or directory exists")
    async def exists(self, path: str) -> str:
        """Check if path exists.

        Args:
            path: Path to check (relative to workspace)

        Returns:
            "true" or "false"
        """
        resolved = self._resolve_path(path)
        return "true" if resolved.exists() else "false"

    @skill_function(description="Create a directory")
    async def mkdir(self, path: str) -> str:
        """Create a directory.

        Args:
            path: Directory path (relative to workspace)

        Returns:
            Success message or error
        """
        resolved = self._resolve_path(path)

        try:
            resolved.mkdir(parents=True, exist_ok=True)
            return f"Created directory: {path}"
        except Exception as e:
            return f"Error creating directory: {e}"

    @skill_function(description="Delete a file")
    async def delete_file(self, path: str) -> str:
        """Delete a file.

        Args:
            path: Path to file (relative to workspace)

        Returns:
            Success message or error
        """
        resolved = self._resolve_path(path)

        if not resolved.exists():
            return f"Error: File not found: {path}"

        if not resolved.is_file():
            return f"Error: Not a file (use delete carefully): {path}"

        try:
            resolved.unlink()
            return f"Deleted: {path}"
        except Exception as e:
            return f"Error deleting file: {e}"
