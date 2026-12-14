"""Clipboard skill for reading and writing system clipboard.

Provides tools for clipboard operations.
"""

from __future__ import annotations

from ..base import BaseSkill, skill_function

# Try to import clipboard library
try:
    import pyperclip
    CLIPBOARD_AVAILABLE = True
except ImportError:
    CLIPBOARD_AVAILABLE = False


class ClipboardSkill(BaseSkill):
    """Clipboard operations: copy and paste text.

    Requires pyperclip: pip install pyperclip

    On Linux, also requires xclip or xsel:
        sudo apt install xclip
    """

    @property
    def name(self) -> str:
        return "clipboard"

    @property
    def description(self) -> str:
        return "Read and write to system clipboard"

    def _check_available(self) -> None:
        """Check if clipboard is available."""
        if not CLIPBOARD_AVAILABLE:
            raise RuntimeError(
                "Clipboard not available. Install with: pip install pyperclip\n"
                "On Linux, also install: sudo apt install xclip"
            )

    @skill_function(description="Copy text to the clipboard")
    async def copy(self, text: str) -> str:
        """Copy text to clipboard.

        Args:
            text: Text to copy to clipboard

        Returns:
            Confirmation message
        """
        self._check_available()

        try:
            pyperclip.copy(text)
            preview = text[:50] + "..." if len(text) > 50 else text
            return f"Copied to clipboard: {preview}"
        except Exception as e:
            return f"Failed to copy to clipboard: {e}"

    @skill_function(description="Get text from the clipboard")
    async def paste(self) -> str:
        """Get clipboard contents.

        Returns:
            Current clipboard text
        """
        self._check_available()

        try:
            content = pyperclip.paste()
            if not content:
                return "Clipboard is empty"
            return f"Clipboard content:\n{content}"
        except Exception as e:
            return f"Failed to read clipboard: {e}"

    @skill_function(description="Clear the clipboard")
    async def clear(self) -> str:
        """Clear clipboard contents.

        Returns:
            Confirmation message
        """
        self._check_available()

        try:
            pyperclip.copy("")
            return "Clipboard cleared"
        except Exception as e:
            return f"Failed to clear clipboard: {e}"
