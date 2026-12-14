"""Scheduled tasks with cron-like recurring actions.

Provides a scheduler for running tasks at specified times or intervals.
"""

from __future__ import annotations

import asyncio
import logging
import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Awaitable
import re

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """Status of a scheduled task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskTrigger(ABC):
    """Base class for task triggers."""

    @abstractmethod
    def next_run(self, from_time: datetime | None = None) -> datetime | None:
        """Calculate the next run time.

        Args:
            from_time: Calculate from this time (default: now)

        Returns:
            Next run time or None if no more runs
        """
        pass

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize trigger to dict."""
        pass

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskTrigger":
        """Deserialize trigger from dict."""
        trigger_type = data.get("type")
        if trigger_type == "cron":
            return CronTrigger.from_dict(data)
        elif trigger_type == "interval":
            return IntervalTrigger.from_dict(data)
        elif trigger_type == "once":
            return OnceTrigger.from_dict(data)
        else:
            raise ValueError(f"Unknown trigger type: {trigger_type}")


class CronTrigger(TaskTrigger):
    """Cron-like scheduling trigger.

    Supports standard cron expressions:
    - minute (0-59)
    - hour (0-23)
    - day of month (1-31)
    - month (1-12)
    - day of week (0-6, 0=Sunday)

    Special characters:
    - * : any value
    - */n : every n units
    - n-m : range from n to m
    - n,m : specific values n and m
    """

    def __init__(
        self,
        minute: str = "*",
        hour: str = "*",
        day: str = "*",
        month: str = "*",
        weekday: str = "*",
    ):
        """Initialize cron trigger.

        Args:
            minute: Minute field (0-59)
            hour: Hour field (0-23)
            day: Day of month field (1-31)
            month: Month field (1-12)
            weekday: Day of week field (0-6, 0=Sunday)
        """
        self.minute = minute
        self.hour = hour
        self.day = day
        self.month = month
        self.weekday = weekday

        # Parse and validate
        self._minute_values = self._parse_field(minute, 0, 59)
        self._hour_values = self._parse_field(hour, 0, 23)
        self._day_values = self._parse_field(day, 1, 31)
        self._month_values = self._parse_field(month, 1, 12)
        self._weekday_values = self._parse_field(weekday, 0, 6)

    @classmethod
    def from_expression(cls, expression: str) -> "CronTrigger":
        """Create from cron expression string.

        Args:
            expression: Cron expression (5 fields separated by space)

        Returns:
            CronTrigger instance
        """
        parts = expression.strip().split()
        if len(parts) != 5:
            raise ValueError(f"Invalid cron expression: {expression}")

        return cls(
            minute=parts[0],
            hour=parts[1],
            day=parts[2],
            month=parts[3],
            weekday=parts[4],
        )

    @classmethod
    def daily(cls, hour: int = 0, minute: int = 0) -> "CronTrigger":
        """Create a daily trigger."""
        return cls(minute=str(minute), hour=str(hour))

    @classmethod
    def hourly(cls, minute: int = 0) -> "CronTrigger":
        """Create an hourly trigger."""
        return cls(minute=str(minute))

    @classmethod
    def weekly(cls, weekday: int = 0, hour: int = 0, minute: int = 0) -> "CronTrigger":
        """Create a weekly trigger."""
        return cls(minute=str(minute), hour=str(hour), weekday=str(weekday))

    def _parse_field(self, field: str, min_val: int, max_val: int) -> set[int]:
        """Parse a cron field into a set of values."""
        values = set()

        for part in field.split(","):
            part = part.strip()

            if part == "*":
                values.update(range(min_val, max_val + 1))
            elif part.startswith("*/"):
                step = int(part[2:])
                values.update(range(min_val, max_val + 1, step))
            elif "-" in part:
                start, end = part.split("-")
                values.update(range(int(start), int(end) + 1))
            else:
                values.add(int(part))

        # Validate
        for v in values:
            if v < min_val or v > max_val:
                raise ValueError(f"Value {v} out of range [{min_val}, {max_val}]")

        return values

    def next_run(self, from_time: datetime | None = None) -> datetime | None:
        """Calculate the next run time."""
        if from_time is None:
            from_time = datetime.now()

        # Start from next minute
        current = from_time.replace(second=0, microsecond=0) + timedelta(minutes=1)

        # Search for next valid time (limit to avoid infinite loop)
        for _ in range(366 * 24 * 60):  # Max 1 year of minutes
            if self._matches(current):
                return current
            current += timedelta(minutes=1)

        return None

    def _matches(self, dt: datetime) -> bool:
        """Check if datetime matches the cron pattern."""
        return (
            dt.minute in self._minute_values
            and dt.hour in self._hour_values
            and dt.day in self._day_values
            and dt.month in self._month_values
            and dt.weekday() in self._weekday_values  # Python: 0=Monday
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "cron",
            "minute": self.minute,
            "hour": self.hour,
            "day": self.day,
            "month": self.month,
            "weekday": self.weekday,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CronTrigger":
        return cls(
            minute=data.get("minute", "*"),
            hour=data.get("hour", "*"),
            day=data.get("day", "*"),
            month=data.get("month", "*"),
            weekday=data.get("weekday", "*"),
        )

    def __repr__(self) -> str:
        return f"CronTrigger({self.minute} {self.hour} {self.day} {self.month} {self.weekday})"


class IntervalTrigger(TaskTrigger):
    """Interval-based trigger.

    Runs task at fixed intervals.
    """

    def __init__(
        self,
        seconds: int = 0,
        minutes: int = 0,
        hours: int = 0,
        days: int = 0,
        start_time: datetime | None = None,
    ):
        """Initialize interval trigger.

        Args:
            seconds: Interval seconds
            minutes: Interval minutes
            hours: Interval hours
            days: Interval days
            start_time: First run time (default: now)
        """
        self.interval = timedelta(
            days=days,
            hours=hours,
            minutes=minutes,
            seconds=seconds,
        )

        if self.interval.total_seconds() <= 0:
            raise ValueError("Interval must be positive")

        self.start_time = start_time or datetime.now()
        self._last_run: datetime | None = None

    @classmethod
    def every_seconds(cls, seconds: int) -> "IntervalTrigger":
        """Create trigger that runs every N seconds."""
        return cls(seconds=seconds)

    @classmethod
    def every_minutes(cls, minutes: int) -> "IntervalTrigger":
        """Create trigger that runs every N minutes."""
        return cls(minutes=minutes)

    @classmethod
    def every_hours(cls, hours: int) -> "IntervalTrigger":
        """Create trigger that runs every N hours."""
        return cls(hours=hours)

    def next_run(self, from_time: datetime | None = None) -> datetime | None:
        """Calculate the next run time."""
        if from_time is None:
            from_time = datetime.now()

        # If never run and start_time is in future
        if self._last_run is None:
            if self.start_time > from_time:
                return self.start_time
            # First run now
            return from_time

        # Calculate next based on last run
        next_time = self._last_run + self.interval

        # If next time is in past, calculate next future occurrence
        if next_time <= from_time:
            elapsed = (from_time - self._last_run).total_seconds()
            intervals = int(elapsed / self.interval.total_seconds()) + 1
            next_time = self._last_run + (self.interval * intervals)

        return next_time

    def mark_run(self, run_time: datetime | None = None) -> None:
        """Mark that the task ran at given time."""
        self._last_run = run_time or datetime.now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "interval",
            "seconds": self.interval.total_seconds(),
            "start_time": self.start_time.isoformat(),
            "last_run": self._last_run.isoformat() if self._last_run else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IntervalTrigger":
        trigger = cls(
            seconds=int(data.get("seconds", 0)),
            start_time=datetime.fromisoformat(data["start_time"]) if data.get("start_time") else None,
        )
        if data.get("last_run"):
            trigger._last_run = datetime.fromisoformat(data["last_run"])
        return trigger

    def __repr__(self) -> str:
        return f"IntervalTrigger(every {self.interval})"


class OnceTrigger(TaskTrigger):
    """One-time trigger.

    Runs task once at specified time.
    """

    def __init__(self, run_at: datetime):
        """Initialize once trigger.

        Args:
            run_at: When to run the task
        """
        self.run_at = run_at
        self._has_run = False

    @classmethod
    def at(cls, run_at: datetime) -> "OnceTrigger":
        """Create trigger for specific time."""
        return cls(run_at)

    @classmethod
    def after(cls, delay: timedelta) -> "OnceTrigger":
        """Create trigger for time after delay."""
        return cls(datetime.now() + delay)

    @classmethod
    def in_minutes(cls, minutes: int) -> "OnceTrigger":
        """Create trigger for N minutes from now."""
        return cls.after(timedelta(minutes=minutes))

    def next_run(self, from_time: datetime | None = None) -> datetime | None:
        """Calculate the next run time."""
        if self._has_run:
            return None

        if from_time is None:
            from_time = datetime.now()

        if self.run_at > from_time:
            return self.run_at

        return None

    def mark_run(self) -> None:
        """Mark that the task has run."""
        self._has_run = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "once",
            "run_at": self.run_at.isoformat(),
            "has_run": self._has_run,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OnceTrigger":
        trigger = cls(run_at=datetime.fromisoformat(data["run_at"]))
        trigger._has_run = data.get("has_run", False)
        return trigger

    def __repr__(self) -> str:
        return f"OnceTrigger(at {self.run_at})"


@dataclass
class ScheduledTask:
    """A scheduled task."""

    id: str
    name: str
    trigger: TaskTrigger
    action: str  # Action to execute (can be tool call, prompt, etc.)
    action_type: str = "prompt"  # "prompt", "tool", "callback"
    action_args: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    last_run: datetime | None = None
    last_result: str | None = None
    last_status: TaskStatus = TaskStatus.PENDING
    run_count: int = 0
    max_runs: int | None = None  # None = unlimited
    created_at: datetime = field(default_factory=datetime.now)
    tags: list[str] = field(default_factory=list)

    def should_run(self) -> bool:
        """Check if task should run now."""
        if not self.enabled:
            return False

        if self.max_runs and self.run_count >= self.max_runs:
            return False

        next_run = self.trigger.next_run(self.last_run)
        if next_run is None:
            return False

        return next_run <= datetime.now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "trigger": self.trigger.to_dict(),
            "action": self.action,
            "action_type": self.action_type,
            "action_args": self.action_args,
            "enabled": self.enabled,
            "last_run": self.last_run.isoformat() if self.last_run else None,
            "last_result": self.last_result,
            "last_status": self.last_status.value,
            "run_count": self.run_count,
            "max_runs": self.max_runs,
            "created_at": self.created_at.isoformat(),
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScheduledTask":
        return cls(
            id=data["id"],
            name=data["name"],
            trigger=TaskTrigger.from_dict(data["trigger"]),
            action=data["action"],
            action_type=data.get("action_type", "prompt"),
            action_args=data.get("action_args", {}),
            enabled=data.get("enabled", True),
            last_run=datetime.fromisoformat(data["last_run"]) if data.get("last_run") else None,
            last_result=data.get("last_result"),
            last_status=TaskStatus(data.get("last_status", "pending")),
            run_count=data.get("run_count", 0),
            max_runs=data.get("max_runs"),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(),
            tags=data.get("tags", []),
        )


# Type for task execution callback
TaskCallback = Callable[[ScheduledTask], Awaitable[str]]


class Scheduler:
    """Task scheduler for cron-like recurring actions.

    Manages scheduled tasks and executes them at appropriate times.

    Example:
        scheduler = Scheduler()

        # Add a daily task
        scheduler.add_task(
            name="daily_report",
            trigger=CronTrigger.daily(hour=9),
            action="Generate daily summary report",
        )

        # Add an interval task
        scheduler.add_task(
            name="health_check",
            trigger=IntervalTrigger.every_minutes(5),
            action="Check system health",
        )

        # Start the scheduler
        await scheduler.start(on_task=my_task_handler)
    """

    def __init__(
        self,
        storage_path: Path | str | None = None,
        check_interval: float = 60.0,
    ):
        """Initialize scheduler.

        Args:
            storage_path: Path to persist tasks
            check_interval: How often to check for due tasks (seconds)
        """
        self._storage_path = Path(storage_path) if storage_path else None
        self._check_interval = check_interval
        self._tasks: dict[str, ScheduledTask] = {}
        self._running = False
        self._task_callback: TaskCallback | None = None
        self._run_task: asyncio.Task | None = None

        # Load persisted tasks
        if self._storage_path:
            self._load_tasks()

    def add_task(
        self,
        name: str,
        trigger: TaskTrigger,
        action: str,
        action_type: str = "prompt",
        action_args: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        max_runs: int | None = None,
    ) -> ScheduledTask:
        """Add a scheduled task.

        Args:
            name: Task name
            trigger: When to run
            action: Action to execute
            action_type: Type of action (prompt, tool, callback)
            action_args: Additional arguments for action
            tags: Tags for filtering
            max_runs: Maximum number of runs

        Returns:
            Created task
        """
        # Generate unique ID
        task_id = hashlib.sha256(
            f"{name}:{datetime.now().isoformat()}".encode()
        ).hexdigest()[:12]

        task = ScheduledTask(
            id=task_id,
            name=name,
            trigger=trigger,
            action=action,
            action_type=action_type,
            action_args=action_args or {},
            tags=tags or [],
            max_runs=max_runs,
        )

        self._tasks[task_id] = task
        self._save_tasks()

        logger.info(f"Added scheduled task: {name} ({task_id})")
        return task

    def remove_task(self, task_id: str) -> bool:
        """Remove a scheduled task.

        Args:
            task_id: Task ID to remove

        Returns:
            True if removed, False if not found
        """
        if task_id in self._tasks:
            del self._tasks[task_id]
            self._save_tasks()
            logger.info(f"Removed scheduled task: {task_id}")
            return True
        return False

    def get_task(self, task_id: str) -> ScheduledTask | None:
        """Get a task by ID."""
        return self._tasks.get(task_id)

    def list_tasks(
        self,
        enabled_only: bool = False,
        tags: list[str] | None = None,
    ) -> list[ScheduledTask]:
        """List scheduled tasks.

        Args:
            enabled_only: Only return enabled tasks
            tags: Filter by tags

        Returns:
            List of tasks
        """
        tasks = list(self._tasks.values())

        if enabled_only:
            tasks = [t for t in tasks if t.enabled]

        if tags:
            tasks = [t for t in tasks if any(tag in t.tags for tag in tags)]

        return tasks

    def enable_task(self, task_id: str) -> bool:
        """Enable a task."""
        task = self._tasks.get(task_id)
        if task:
            task.enabled = True
            self._save_tasks()
            return True
        return False

    def disable_task(self, task_id: str) -> bool:
        """Disable a task."""
        task = self._tasks.get(task_id)
        if task:
            task.enabled = False
            self._save_tasks()
            return True
        return False

    def get_due_tasks(self) -> list[ScheduledTask]:
        """Get tasks that are due to run."""
        return [task for task in self._tasks.values() if task.should_run()]

    def get_next_task(self) -> tuple[ScheduledTask, datetime] | None:
        """Get the next task to run.

        Returns:
            Tuple of (task, next_run_time) or None
        """
        next_task = None
        next_time = None

        for task in self._tasks.values():
            if not task.enabled:
                continue

            task_next = task.trigger.next_run(task.last_run)
            if task_next and (next_time is None or task_next < next_time):
                next_task = task
                next_time = task_next

        if next_task and next_time:
            return (next_task, next_time)
        return None

    async def start(self, on_task: TaskCallback) -> None:
        """Start the scheduler.

        Args:
            on_task: Callback to execute tasks
        """
        if self._running:
            return

        self._running = True
        self._task_callback = on_task
        self._run_task = asyncio.create_task(self._run_loop())

        logger.info("Scheduler started")

    async def stop(self) -> None:
        """Stop the scheduler."""
        self._running = False

        if self._run_task:
            self._run_task.cancel()
            try:
                await self._run_task
            except asyncio.CancelledError:
                pass

        logger.info("Scheduler stopped")

    async def _run_loop(self) -> None:
        """Main scheduler loop."""
        while self._running:
            try:
                # Check for due tasks
                due_tasks = self.get_due_tasks()

                for task in due_tasks:
                    await self._execute_task(task)

                # Sleep until next check
                await asyncio.sleep(self._check_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scheduler error: {e}")
                await asyncio.sleep(self._check_interval)

    async def _execute_task(self, task: ScheduledTask) -> None:
        """Execute a scheduled task."""
        if not self._task_callback:
            logger.warning("No task callback configured")
            return

        logger.info(f"Executing scheduled task: {task.name}")
        task.last_status = TaskStatus.RUNNING

        try:
            result = await self._task_callback(task)

            task.last_run = datetime.now()
            task.last_result = result
            task.last_status = TaskStatus.COMPLETED
            task.run_count += 1

            # Mark trigger as run (for interval/once triggers)
            if isinstance(task.trigger, IntervalTrigger):
                task.trigger.mark_run(task.last_run)
            elif isinstance(task.trigger, OnceTrigger):
                task.trigger.mark_run()

            logger.info(f"Task {task.name} completed successfully")

        except Exception as e:
            logger.error(f"Task {task.name} failed: {e}")
            task.last_run = datetime.now()
            task.last_result = f"Error: {e}"
            task.last_status = TaskStatus.FAILED
            task.run_count += 1

        self._save_tasks()

    async def run_task_now(self, task_id: str) -> str | None:
        """Run a task immediately.

        Args:
            task_id: Task to run

        Returns:
            Task result or None if not found
        """
        task = self._tasks.get(task_id)
        if not task:
            return None

        await self._execute_task(task)
        return task.last_result

    def _save_tasks(self) -> None:
        """Save tasks to storage."""
        if not self._storage_path:
            return

        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            data = {task_id: task.to_dict() for task_id, task in self._tasks.items()}
            self._storage_path.write_text(json.dumps(data, indent=2))
        except Exception as e:
            logger.error(f"Failed to save tasks: {e}")

    def _load_tasks(self) -> None:
        """Load tasks from storage."""
        if not self._storage_path or not self._storage_path.exists():
            return

        try:
            data = json.loads(self._storage_path.read_text())
            for task_id, task_data in data.items():
                self._tasks[task_id] = ScheduledTask.from_dict(task_data)
            logger.info(f"Loaded {len(self._tasks)} scheduled tasks")
        except Exception as e:
            logger.error(f"Failed to load tasks: {e}")

    @property
    def is_running(self) -> bool:
        """Check if scheduler is running."""
        return self._running

    def __len__(self) -> int:
        """Number of scheduled tasks."""
        return len(self._tasks)
