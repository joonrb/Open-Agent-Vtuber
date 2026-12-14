"""Background monitoring for files, APIs, and conditions.

Provides watchers that trigger on events like file changes or API responses.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Awaitable

import httpx

logger = logging.getLogger(__name__)


class EventType(Enum):
    """Types of watch events."""
    FILE_CREATED = "file_created"
    FILE_MODIFIED = "file_modified"
    FILE_DELETED = "file_deleted"
    API_RESPONSE = "api_response"
    API_ERROR = "api_error"
    CONDITION_MET = "condition_met"
    CONDITION_CHANGED = "condition_changed"


@dataclass
class WatchEvent:
    """An event from a watcher."""
    type: EventType
    source: str  # Watcher ID
    data: dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "source": self.source,
            "data": self.data,
            "timestamp": self.timestamp.isoformat(),
        }


# Event handler callback type
EventHandler = Callable[[WatchEvent], Awaitable[None]]


class Watcher(ABC):
    """Base class for all watchers."""

    def __init__(self, watcher_id: str, name: str):
        """Initialize watcher.

        Args:
            watcher_id: Unique identifier
            name: Human-readable name
        """
        self.id = watcher_id
        self.name = name
        self.enabled = True
        self._running = False
        self._handler: EventHandler | None = None

    @abstractmethod
    async def start(self, handler: EventHandler) -> None:
        """Start watching.

        Args:
            handler: Callback for events
        """
        pass

    @abstractmethod
    async def stop(self) -> None:
        """Stop watching."""
        pass

    @abstractmethod
    async def check_now(self) -> WatchEvent | None:
        """Check for event immediately.

        Returns:
            Event if triggered, None otherwise
        """
        pass

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize watcher configuration."""
        pass

    @property
    def is_running(self) -> bool:
        return self._running


class FileWatcher(Watcher):
    """Watch for file system changes.

    Monitors files or directories for:
    - Creation
    - Modification
    - Deletion

    Uses polling for cross-platform compatibility.
    """

    def __init__(
        self,
        watcher_id: str,
        name: str,
        path: Path | str,
        patterns: list[str] | None = None,
        recursive: bool = False,
        poll_interval: float = 5.0,
    ):
        """Initialize file watcher.

        Args:
            watcher_id: Unique identifier
            name: Human-readable name
            path: File or directory to watch
            patterns: Glob patterns to match (e.g., ["*.py", "*.txt"])
            recursive: Watch subdirectories
            poll_interval: Seconds between checks
        """
        super().__init__(watcher_id, name)
        self.path = Path(path)
        self.patterns = patterns or ["*"]
        self.recursive = recursive
        self.poll_interval = poll_interval

        self._file_hashes: dict[str, str] = {}
        self._task: asyncio.Task | None = None

    async def start(self, handler: EventHandler) -> None:
        """Start watching."""
        if self._running:
            return

        self._handler = handler
        self._running = True

        # Initialize file hashes
        self._update_file_hashes()

        # Start polling task
        self._task = asyncio.create_task(self._poll_loop())

        logger.info(f"FileWatcher {self.name} started watching {self.path}")

    async def stop(self) -> None:
        """Stop watching."""
        self._running = False

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        logger.info(f"FileWatcher {self.name} stopped")

    async def check_now(self) -> WatchEvent | None:
        """Check for changes immediately."""
        events = self._check_changes()
        return events[0] if events else None

    async def _poll_loop(self) -> None:
        """Polling loop."""
        while self._running:
            try:
                events = self._check_changes()

                for event in events:
                    if self._handler:
                        await self._handler(event)

                await asyncio.sleep(self.poll_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"FileWatcher error: {e}")
                await asyncio.sleep(self.poll_interval)

    def _check_changes(self) -> list[WatchEvent]:
        """Check for file changes."""
        events = []
        current_files = self._get_matching_files()
        current_hashes: dict[str, str] = {}

        for file_path in current_files:
            path_str = str(file_path)
            file_hash = self._hash_file(file_path)
            current_hashes[path_str] = file_hash

            if path_str not in self._file_hashes:
                # New file
                events.append(WatchEvent(
                    type=EventType.FILE_CREATED,
                    source=self.id,
                    data={
                        "path": path_str,
                        "size": file_path.stat().st_size if file_path.exists() else 0,
                    },
                ))
            elif self._file_hashes[path_str] != file_hash:
                # Modified file
                events.append(WatchEvent(
                    type=EventType.FILE_MODIFIED,
                    source=self.id,
                    data={
                        "path": path_str,
                        "size": file_path.stat().st_size if file_path.exists() else 0,
                    },
                ))

        # Check for deleted files
        for path_str in self._file_hashes:
            if path_str not in current_hashes:
                events.append(WatchEvent(
                    type=EventType.FILE_DELETED,
                    source=self.id,
                    data={"path": path_str},
                ))

        # Update state
        self._file_hashes = current_hashes

        return events

    def _get_matching_files(self) -> list[Path]:
        """Get files matching patterns."""
        files = []

        if not self.path.exists():
            return files

        if self.path.is_file():
            return [self.path]

        for pattern in self.patterns:
            if self.recursive:
                files.extend(self.path.rglob(pattern))
            else:
                files.extend(self.path.glob(pattern))

        return [f for f in files if f.is_file()]

    def _hash_file(self, path: Path) -> str:
        """Get hash of file contents + mtime."""
        try:
            stat = path.stat()
            # Hash mtime and size for quick change detection
            return hashlib.md5(
                f"{stat.st_mtime}:{stat.st_size}".encode()
            ).hexdigest()
        except Exception:
            return ""

    def _update_file_hashes(self) -> None:
        """Update internal file hash state."""
        for file_path in self._get_matching_files():
            self._file_hashes[str(file_path)] = self._hash_file(file_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "file",
            "id": self.id,
            "name": self.name,
            "path": str(self.path),
            "patterns": self.patterns,
            "recursive": self.recursive,
            "poll_interval": self.poll_interval,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FileWatcher":
        watcher = cls(
            watcher_id=data["id"],
            name=data["name"],
            path=data["path"],
            patterns=data.get("patterns"),
            recursive=data.get("recursive", False),
            poll_interval=data.get("poll_interval", 5.0),
        )
        watcher.enabled = data.get("enabled", True)
        return watcher


class APIWatcher(Watcher):
    """Watch an API endpoint for changes or conditions.

    Polls an API endpoint and triggers events based on:
    - Response changes
    - Specific conditions being met
    - Errors
    """

    def __init__(
        self,
        watcher_id: str,
        name: str,
        url: str,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        condition: str | None = None,  # JSONPath or simple path like "data.status"
        expected_value: Any = None,
        poll_interval: float = 60.0,
        timeout: float = 30.0,
    ):
        """Initialize API watcher.

        Args:
            watcher_id: Unique identifier
            name: Human-readable name
            url: API endpoint URL
            method: HTTP method
            headers: Request headers
            body: Request body (for POST, etc.)
            condition: Path to value to check (e.g., "data.status")
            expected_value: Value to trigger on (if None, triggers on any change)
            poll_interval: Seconds between checks
            timeout: Request timeout
        """
        super().__init__(watcher_id, name)
        self.url = url
        self.method = method.upper()
        self.headers = headers or {}
        self.body = body
        self.condition = condition
        self.expected_value = expected_value
        self.poll_interval = poll_interval
        self.timeout = timeout

        self._last_response: Any = None
        self._last_value: Any = None
        self._task: asyncio.Task | None = None

    async def start(self, handler: EventHandler) -> None:
        """Start watching."""
        if self._running:
            return

        self._handler = handler
        self._running = True

        # Initialize with first check
        await self._fetch_and_update()

        # Start polling task
        self._task = asyncio.create_task(self._poll_loop())

        logger.info(f"APIWatcher {self.name} started watching {self.url}")

    async def stop(self) -> None:
        """Stop watching."""
        self._running = False

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        logger.info(f"APIWatcher {self.name} stopped")

    async def check_now(self) -> WatchEvent | None:
        """Check API immediately."""
        return await self._check_api()

    async def _poll_loop(self) -> None:
        """Polling loop."""
        while self._running:
            try:
                await asyncio.sleep(self.poll_interval)

                event = await self._check_api()
                if event and self._handler:
                    await self._handler(event)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"APIWatcher error: {e}")
                await asyncio.sleep(self.poll_interval)

    async def _check_api(self) -> WatchEvent | None:
        """Check API for changes or conditions."""
        try:
            response = await self._fetch()

            if self.condition:
                # Check specific condition
                current_value = self._extract_value(response, self.condition)

                if self.expected_value is not None:
                    # Check if value matches expected
                    if current_value == self.expected_value and self._last_value != self.expected_value:
                        self._last_value = current_value
                        return WatchEvent(
                            type=EventType.CONDITION_MET,
                            source=self.id,
                            data={
                                "condition": self.condition,
                                "value": current_value,
                                "expected": self.expected_value,
                                "url": self.url,
                            },
                        )
                else:
                    # Trigger on any change
                    if self._last_value is not None and current_value != self._last_value:
                        old_value = self._last_value
                        self._last_value = current_value
                        return WatchEvent(
                            type=EventType.CONDITION_CHANGED,
                            source=self.id,
                            data={
                                "condition": self.condition,
                                "old_value": old_value,
                                "new_value": current_value,
                                "url": self.url,
                            },
                        )

                self._last_value = current_value

            else:
                # No condition - trigger on any response change
                response_hash = hashlib.md5(json.dumps(response, sort_keys=True).encode()).hexdigest()

                if self._last_response is not None and response_hash != self._last_response:
                    self._last_response = response_hash
                    return WatchEvent(
                        type=EventType.API_RESPONSE,
                        source=self.id,
                        data={
                            "url": self.url,
                            "response": response,
                        },
                    )

                self._last_response = response_hash

        except Exception as e:
            logger.error(f"API fetch error: {e}")
            return WatchEvent(
                type=EventType.API_ERROR,
                source=self.id,
                data={
                    "url": self.url,
                    "error": str(e),
                },
            )

        return None

    async def _fetch(self) -> Any:
        """Fetch API response."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            if self.method == "GET":
                response = await client.get(self.url, headers=self.headers)
            elif self.method == "POST":
                response = await client.post(self.url, headers=self.headers, json=self.body)
            else:
                response = await client.request(self.method, self.url, headers=self.headers, json=self.body)

            response.raise_for_status()

            # Try to parse as JSON
            try:
                return response.json()
            except Exception:
                return response.text

    async def _fetch_and_update(self) -> None:
        """Fetch and update internal state without triggering."""
        try:
            response = await self._fetch()

            if self.condition:
                self._last_value = self._extract_value(response, self.condition)
            else:
                self._last_response = hashlib.md5(
                    json.dumps(response, sort_keys=True).encode()
                ).hexdigest()

        except Exception as e:
            logger.warning(f"Initial API fetch failed: {e}")

    def _extract_value(self, data: Any, path: str) -> Any:
        """Extract value from data using dot path.

        Args:
            data: JSON data
            path: Dot-separated path (e.g., "data.items.0.name")

        Returns:
            Extracted value or None
        """
        parts = path.split(".")
        current = data

        for part in parts:
            if current is None:
                return None

            if isinstance(current, dict):
                current = current.get(part)
            elif isinstance(current, list):
                try:
                    index = int(part)
                    current = current[index] if 0 <= index < len(current) else None
                except ValueError:
                    return None
            else:
                return None

        return current

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "api",
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "method": self.method,
            "headers": self.headers,
            "body": self.body,
            "condition": self.condition,
            "expected_value": self.expected_value,
            "poll_interval": self.poll_interval,
            "timeout": self.timeout,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "APIWatcher":
        watcher = cls(
            watcher_id=data["id"],
            name=data["name"],
            url=data["url"],
            method=data.get("method", "GET"),
            headers=data.get("headers"),
            body=data.get("body"),
            condition=data.get("condition"),
            expected_value=data.get("expected_value"),
            poll_interval=data.get("poll_interval", 60.0),
            timeout=data.get("timeout", 30.0),
        )
        watcher.enabled = data.get("enabled", True)
        return watcher


class ConditionWatcher(Watcher):
    """Watch for arbitrary conditions via callback.

    Allows watching for any condition that can be checked programmatically.
    """

    def __init__(
        self,
        watcher_id: str,
        name: str,
        check_fn: Callable[[], Awaitable[tuple[bool, dict[str, Any]]]],
        poll_interval: float = 10.0,
        trigger_once: bool = False,
    ):
        """Initialize condition watcher.

        Args:
            watcher_id: Unique identifier
            name: Human-readable name
            check_fn: Async function that returns (condition_met, data)
            poll_interval: Seconds between checks
            trigger_once: If True, stop after first trigger
        """
        super().__init__(watcher_id, name)
        self.check_fn = check_fn
        self.poll_interval = poll_interval
        self.trigger_once = trigger_once

        self._triggered = False
        self._task: asyncio.Task | None = None

    async def start(self, handler: EventHandler) -> None:
        """Start watching."""
        if self._running:
            return

        self._handler = handler
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())

        logger.info(f"ConditionWatcher {self.name} started")

    async def stop(self) -> None:
        """Stop watching."""
        self._running = False

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        logger.info(f"ConditionWatcher {self.name} stopped")

    async def check_now(self) -> WatchEvent | None:
        """Check condition immediately."""
        try:
            met, data = await self.check_fn()

            if met and not (self.trigger_once and self._triggered):
                self._triggered = True
                return WatchEvent(
                    type=EventType.CONDITION_MET,
                    source=self.id,
                    data=data,
                )

        except Exception as e:
            logger.error(f"Condition check error: {e}")

        return None

    async def _poll_loop(self) -> None:
        """Polling loop."""
        while self._running:
            try:
                event = await self.check_now()

                if event and self._handler:
                    await self._handler(event)

                    if self.trigger_once:
                        await self.stop()
                        break

                await asyncio.sleep(self.poll_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"ConditionWatcher error: {e}")
                await asyncio.sleep(self.poll_interval)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "condition",
            "id": self.id,
            "name": self.name,
            "poll_interval": self.poll_interval,
            "trigger_once": self.trigger_once,
            "enabled": self.enabled,
            # Note: check_fn cannot be serialized
        }


class Monitor:
    """Central monitor for managing watchers.

    Example:
        monitor = Monitor()

        # Watch a file
        monitor.add_file_watcher(
            name="config_changes",
            path="/app/config.yaml",
        )

        # Watch an API
        monitor.add_api_watcher(
            name="stock_price",
            url="https://api.example.com/price",
            condition="data.price",
            expected_value=100,
        )

        # Start monitoring
        await monitor.start(on_event=my_handler)
    """

    def __init__(self, storage_path: Path | str | None = None):
        """Initialize monitor.

        Args:
            storage_path: Path to persist watcher configs
        """
        self._storage_path = Path(storage_path) if storage_path else None
        self._watchers: dict[str, Watcher] = {}
        self._running = False
        self._event_handler: EventHandler | None = None

    def add_file_watcher(
        self,
        name: str,
        path: Path | str,
        patterns: list[str] | None = None,
        recursive: bool = False,
        poll_interval: float = 5.0,
    ) -> FileWatcher:
        """Add a file watcher.

        Args:
            name: Watcher name
            path: Path to watch
            patterns: Glob patterns
            recursive: Watch subdirectories
            poll_interval: Check interval

        Returns:
            Created watcher
        """
        watcher_id = hashlib.sha256(f"file:{name}:{path}".encode()).hexdigest()[:12]

        watcher = FileWatcher(
            watcher_id=watcher_id,
            name=name,
            path=path,
            patterns=patterns,
            recursive=recursive,
            poll_interval=poll_interval,
        )

        self._watchers[watcher_id] = watcher
        self._save_watchers()

        logger.info(f"Added file watcher: {name}")
        return watcher

    def add_api_watcher(
        self,
        name: str,
        url: str,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        condition: str | None = None,
        expected_value: Any = None,
        poll_interval: float = 60.0,
    ) -> APIWatcher:
        """Add an API watcher.

        Args:
            name: Watcher name
            url: API URL
            method: HTTP method
            headers: Request headers
            body: Request body
            condition: Value path to check
            expected_value: Expected value
            poll_interval: Check interval

        Returns:
            Created watcher
        """
        watcher_id = hashlib.sha256(f"api:{name}:{url}".encode()).hexdigest()[:12]

        watcher = APIWatcher(
            watcher_id=watcher_id,
            name=name,
            url=url,
            method=method,
            headers=headers,
            body=body,
            condition=condition,
            expected_value=expected_value,
            poll_interval=poll_interval,
        )

        self._watchers[watcher_id] = watcher
        self._save_watchers()

        logger.info(f"Added API watcher: {name}")
        return watcher

    def add_condition_watcher(
        self,
        name: str,
        check_fn: Callable[[], Awaitable[tuple[bool, dict[str, Any]]]],
        poll_interval: float = 10.0,
        trigger_once: bool = False,
    ) -> ConditionWatcher:
        """Add a condition watcher.

        Args:
            name: Watcher name
            check_fn: Condition check function
            poll_interval: Check interval
            trigger_once: Stop after first trigger

        Returns:
            Created watcher
        """
        watcher_id = hashlib.sha256(f"condition:{name}:{datetime.now().isoformat()}".encode()).hexdigest()[:12]

        watcher = ConditionWatcher(
            watcher_id=watcher_id,
            name=name,
            check_fn=check_fn,
            poll_interval=poll_interval,
            trigger_once=trigger_once,
        )

        self._watchers[watcher_id] = watcher
        # Note: condition watchers can't be persisted (callback function)

        logger.info(f"Added condition watcher: {name}")
        return watcher

    def remove_watcher(self, watcher_id: str) -> bool:
        """Remove a watcher.

        Args:
            watcher_id: Watcher to remove

        Returns:
            True if removed
        """
        if watcher_id in self._watchers:
            watcher = self._watchers[watcher_id]
            if watcher.is_running:
                asyncio.create_task(watcher.stop())
            del self._watchers[watcher_id]
            self._save_watchers()
            return True
        return False

    def get_watcher(self, watcher_id: str) -> Watcher | None:
        """Get watcher by ID."""
        return self._watchers.get(watcher_id)

    def list_watchers(self, enabled_only: bool = False) -> list[Watcher]:
        """List all watchers."""
        watchers = list(self._watchers.values())
        if enabled_only:
            watchers = [w for w in watchers if w.enabled]
        return watchers

    async def start(self, on_event: EventHandler) -> None:
        """Start all watchers.

        Args:
            on_event: Handler for watch events
        """
        if self._running:
            return

        self._running = True
        self._event_handler = on_event

        for watcher in self._watchers.values():
            if watcher.enabled:
                await watcher.start(on_event)

        logger.info(f"Monitor started with {len(self._watchers)} watchers")

    async def stop(self) -> None:
        """Stop all watchers."""
        self._running = False

        for watcher in self._watchers.values():
            if watcher.is_running:
                await watcher.stop()

        logger.info("Monitor stopped")

    async def check_all_now(self) -> list[WatchEvent]:
        """Check all watchers immediately.

        Returns:
            List of triggered events
        """
        events = []
        for watcher in self._watchers.values():
            if watcher.enabled:
                event = await watcher.check_now()
                if event:
                    events.append(event)
        return events

    def _save_watchers(self) -> None:
        """Save watcher configs to storage."""
        if not self._storage_path:
            return

        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            data = {}
            for watcher_id, watcher in self._watchers.items():
                # Skip condition watchers (can't serialize callbacks)
                if isinstance(watcher, ConditionWatcher):
                    continue
                data[watcher_id] = watcher.to_dict()
            self._storage_path.write_text(json.dumps(data, indent=2))
        except Exception as e:
            logger.error(f"Failed to save watchers: {e}")

    def _load_watchers(self) -> None:
        """Load watcher configs from storage."""
        if not self._storage_path or not self._storage_path.exists():
            return

        try:
            data = json.loads(self._storage_path.read_text())
            for watcher_id, watcher_data in data.items():
                watcher_type = watcher_data.get("type")
                if watcher_type == "file":
                    self._watchers[watcher_id] = FileWatcher.from_dict(watcher_data)
                elif watcher_type == "api":
                    self._watchers[watcher_id] = APIWatcher.from_dict(watcher_data)
            logger.info(f"Loaded {len(self._watchers)} watchers")
        except Exception as e:
            logger.error(f"Failed to load watchers: {e}")

    @property
    def is_running(self) -> bool:
        return self._running

    def __len__(self) -> int:
        return len(self._watchers)
