"""Notes skill for managing markdown notes.

Provides tools for creating, reading, updating, and searching notes.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from ..base import BaseSkill, skill_function


class NotesSkill(BaseSkill):
    """Notes management: create, read, update, search markdown notes.

    Notes are stored as markdown files in the workspace/notes directory.
    """

    def __init__(self, workspace: Path | str | None = None):
        """Initialize notes skill.

        Args:
            workspace: Base workspace directory (notes stored in workspace/notes/)
        """
        self._workspace = Path(workspace) if workspace else Path.home() / ".agent"
        self._notes_dir = self._workspace / "notes"

    @property
    def name(self) -> str:
        return "notes"

    @property
    def description(self) -> str:
        return "Create, read, update, and search markdown notes"

    def _ensure_notes_dir(self) -> Path:
        """Ensure notes directory exists."""
        self._notes_dir.mkdir(parents=True, exist_ok=True)
        return self._notes_dir

    def _sanitize_filename(self, title: str) -> str:
        """Convert title to safe filename."""
        # Remove or replace unsafe characters
        safe = re.sub(r'[^\w\s-]', '', title.lower())
        safe = re.sub(r'[-\s]+', '-', safe).strip('-')
        return safe[:50] or "untitled"

    def _get_note_path(self, title: str) -> Path:
        """Get path for a note by title."""
        filename = self._sanitize_filename(title) + ".md"
        return self._notes_dir / filename

    @skill_function(description="Create a new note with title and content")
    async def create(
        self,
        title: str,
        content: str,
        tags: str = "",
    ) -> str:
        """Create a new note.

        Args:
            title: Note title
            content: Note content (markdown)
            tags: Comma-separated tags

        Returns:
            Confirmation message
        """
        self._ensure_notes_dir()
        note_path = self._get_note_path(title)

        if note_path.exists():
            return f"Note '{title}' already exists. Use update to modify it."

        # Build note with frontmatter
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        now = datetime.now().isoformat()

        frontmatter = [
            "---",
            f"title: {title}",
            f"created: {now}",
            f"modified: {now}",
        ]
        if tag_list:
            frontmatter.append(f"tags: [{', '.join(tag_list)}]")
        frontmatter.append("---")
        frontmatter.append("")

        full_content = "\n".join(frontmatter) + content

        note_path.write_text(full_content)
        return f"Created note: {title} ({note_path.name})"

    @skill_function(description="Read a note by title")
    async def read(self, title: str) -> str:
        """Read a note.

        Args:
            title: Note title

        Returns:
            Note content
        """
        note_path = self._get_note_path(title)

        if not note_path.exists():
            # Try to find by partial match
            matches = await self._find_notes(title)
            if matches:
                return f"Note '{title}' not found. Did you mean: {', '.join(matches[:5])}"
            return f"Note '{title}' not found."

        content = note_path.read_text()
        return content

    @skill_function(description="Update an existing note")
    async def update(
        self,
        title: str,
        content: str,
        append: bool = False,
    ) -> str:
        """Update a note.

        Args:
            title: Note title
            content: New content (or content to append)
            append: If True, append to existing content

        Returns:
            Confirmation message
        """
        note_path = self._get_note_path(title)

        if not note_path.exists():
            return f"Note '{title}' not found. Use create to make a new note."

        existing = note_path.read_text()

        # Update modified timestamp in frontmatter
        now = datetime.now().isoformat()
        existing = re.sub(
            r'modified: .+',
            f'modified: {now}',
            existing
        )

        if append:
            # Append content
            new_content = existing.rstrip() + "\n\n" + content
        else:
            # Replace content after frontmatter
            parts = existing.split("---", 2)
            if len(parts) >= 3:
                new_content = parts[0] + "---" + parts[1] + "---\n\n" + content
            else:
                new_content = content

        note_path.write_text(new_content)
        action = "appended to" if append else "updated"
        return f"Note {action}: {title}"

    @skill_function(description="Delete a note")
    async def delete(self, title: str) -> str:
        """Delete a note.

        Args:
            title: Note title

        Returns:
            Confirmation message
        """
        note_path = self._get_note_path(title)

        if not note_path.exists():
            return f"Note '{title}' not found."

        note_path.unlink()
        return f"Deleted note: {title}"

    @skill_function(description="List all notes")
    async def list_notes(self, tag: str = "") -> str:
        """List all notes.

        Args:
            tag: Optional tag to filter by

        Returns:
            List of notes
        """
        self._ensure_notes_dir()

        notes = list(self._notes_dir.glob("*.md"))
        if not notes:
            return "No notes found."

        results = []
        for note_path in sorted(notes, key=lambda p: p.stat().st_mtime, reverse=True):
            content = note_path.read_text()

            # Extract title from frontmatter
            title_match = re.search(r'title: (.+)', content)
            title = title_match.group(1) if title_match else note_path.stem

            # Extract tags
            tags_match = re.search(r'tags: \[(.+)\]', content)
            note_tags = [t.strip() for t in tags_match.group(1).split(",")] if tags_match else []

            # Filter by tag if specified
            if tag and tag.lower() not in [t.lower() for t in note_tags]:
                continue

            # Get modified date
            modified_match = re.search(r'modified: (.+)', content)
            modified = modified_match.group(1)[:10] if modified_match else "unknown"

            tag_str = f" [{', '.join(note_tags)}]" if note_tags else ""
            results.append(f"- {title}{tag_str} ({modified})")

        if not results:
            return f"No notes found with tag '{tag}'."

        return f"Notes ({len(results)}):\n" + "\n".join(results)

    @skill_function(description="Search notes by content")
    async def search(self, query: str, limit: int = 10) -> str:
        """Search notes by content.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            Matching notes with excerpts
        """
        self._ensure_notes_dir()

        notes = list(self._notes_dir.glob("*.md"))
        if not notes:
            return "No notes to search."

        query_lower = query.lower()
        matches = []

        for note_path in notes:
            content = note_path.read_text()
            content_lower = content.lower()

            if query_lower in content_lower:
                # Extract title
                title_match = re.search(r'title: (.+)', content)
                title = title_match.group(1) if title_match else note_path.stem

                # Find excerpt around match
                idx = content_lower.find(query_lower)
                start = max(0, idx - 50)
                end = min(len(content), idx + len(query) + 50)
                excerpt = content[start:end].replace("\n", " ").strip()
                if start > 0:
                    excerpt = "..." + excerpt
                if end < len(content):
                    excerpt = excerpt + "..."

                matches.append((title, excerpt))

                if len(matches) >= limit:
                    break

        if not matches:
            return f"No notes found matching '{query}'."

        results = [f"Found {len(matches)} matching notes:\n"]
        for title, excerpt in matches:
            results.append(f"**{title}**")
            results.append(f"  {excerpt}")
            results.append("")

        return "\n".join(results)

    async def _find_notes(self, partial_title: str) -> list[str]:
        """Find notes by partial title match."""
        self._ensure_notes_dir()

        notes = list(self._notes_dir.glob("*.md"))
        matches = []

        partial_lower = partial_title.lower()
        for note_path in notes:
            content = note_path.read_text()
            title_match = re.search(r'title: (.+)', content)
            title = title_match.group(1) if title_match else note_path.stem

            if partial_lower in title.lower():
                matches.append(title)

        return matches

    @skill_function(description="Add a tag to a note")
    async def add_tag(self, title: str, tag: str) -> str:
        """Add a tag to a note.

        Args:
            title: Note title
            tag: Tag to add

        Returns:
            Confirmation message
        """
        note_path = self._get_note_path(title)

        if not note_path.exists():
            return f"Note '{title}' not found."

        content = note_path.read_text()

        # Check if tags line exists
        tags_match = re.search(r'tags: \[(.+)\]', content)
        if tags_match:
            existing_tags = [t.strip() for t in tags_match.group(1).split(",")]
            if tag in existing_tags:
                return f"Tag '{tag}' already exists on note."
            existing_tags.append(tag)
            new_tags = ", ".join(existing_tags)
            content = re.sub(r'tags: \[.+\]', f'tags: [{new_tags}]', content)
        else:
            # Add tags line after title
            content = re.sub(
                r'(title: .+\n)',
                f'\\1tags: [{tag}]\n',
                content
            )

        note_path.write_text(content)
        return f"Added tag '{tag}' to note '{title}'."
