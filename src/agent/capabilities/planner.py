"""Multi-step planning for complex task decomposition.

Breaks complex tasks into manageable steps with dependency tracking.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Awaitable
import hashlib

logger = logging.getLogger(__name__)


class StepStatus(Enum):
    """Status of a plan step."""
    PENDING = "pending"
    BLOCKED = "blocked"  # Waiting on dependencies
    READY = "ready"  # Dependencies met, ready to execute
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PlanStatus(Enum):
    """Status of overall plan."""
    DRAFT = "draft"  # Being planned
    READY = "ready"  # Ready to execute
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class PlanStep:
    """A single step in a plan."""

    id: str
    name: str
    description: str
    action: str  # What to do (prompt, tool call, etc.)
    action_type: str = "prompt"  # "prompt", "tool", "human", "conditional"
    action_args: dict[str, Any] = field(default_factory=dict)

    # Dependencies
    depends_on: list[str] = field(default_factory=list)  # Step IDs this depends on

    # Execution state
    status: StepStatus = StepStatus.PENDING
    result: str | None = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    attempts: int = 0
    max_attempts: int = 3

    # Conditional execution
    condition: str | None = None  # Expression to evaluate for conditional steps
    skip_on_failure: bool = False  # Skip this step if dependencies failed

    # Metadata
    estimated_duration: str | None = None  # Human readable estimate
    tags: list[str] = field(default_factory=list)

    def is_ready(self, completed_steps: set[str]) -> bool:
        """Check if step is ready to execute.

        Args:
            completed_steps: Set of completed step IDs

        Returns:
            True if all dependencies are met
        """
        if self.status not in [StepStatus.PENDING, StepStatus.BLOCKED]:
            return False

        return all(dep_id in completed_steps for dep_id in self.depends_on)

    def can_retry(self) -> bool:
        """Check if step can be retried."""
        return self.status == StepStatus.FAILED and self.attempts < self.max_attempts

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "action": self.action,
            "action_type": self.action_type,
            "action_args": self.action_args,
            "depends_on": self.depends_on,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "condition": self.condition,
            "skip_on_failure": self.skip_on_failure,
            "estimated_duration": self.estimated_duration,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlanStep":
        step = cls(
            id=data["id"],
            name=data["name"],
            description=data["description"],
            action=data["action"],
            action_type=data.get("action_type", "prompt"),
            action_args=data.get("action_args", {}),
            depends_on=data.get("depends_on", []),
            status=StepStatus(data.get("status", "pending")),
            result=data.get("result"),
            error=data.get("error"),
            attempts=data.get("attempts", 0),
            max_attempts=data.get("max_attempts", 3),
            condition=data.get("condition"),
            skip_on_failure=data.get("skip_on_failure", False),
            estimated_duration=data.get("estimated_duration"),
            tags=data.get("tags", []),
        )
        if data.get("started_at"):
            step.started_at = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            step.completed_at = datetime.fromisoformat(data["completed_at"])
        return step


@dataclass
class Plan:
    """A multi-step execution plan."""

    id: str
    name: str
    goal: str  # Original task/goal
    steps: list[PlanStep] = field(default_factory=list)
    status: PlanStatus = PlanStatus.DRAFT
    created_at: datetime = field(default_factory=datetime.now)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    context: dict[str, Any] = field(default_factory=dict)  # Shared context between steps
    tags: list[str] = field(default_factory=list)

    def add_step(
        self,
        name: str,
        description: str,
        action: str,
        action_type: str = "prompt",
        action_args: dict[str, Any] | None = None,
        depends_on: list[str] | None = None,
        **kwargs,
    ) -> PlanStep:
        """Add a step to the plan.

        Args:
            name: Step name
            description: What the step does
            action: Action to execute
            action_type: Type of action
            action_args: Additional action arguments
            depends_on: List of step IDs this depends on
            **kwargs: Additional step parameters

        Returns:
            Created step
        """
        step_id = f"step_{len(self.steps) + 1}"

        step = PlanStep(
            id=step_id,
            name=name,
            description=description,
            action=action,
            action_type=action_type,
            action_args=action_args or {},
            depends_on=depends_on or [],
            **kwargs,
        )

        self.steps.append(step)
        return step

    def get_step(self, step_id: str) -> PlanStep | None:
        """Get step by ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def get_ready_steps(self) -> list[PlanStep]:
        """Get steps that are ready to execute."""
        completed = {s.id for s in self.steps if s.status == StepStatus.COMPLETED}
        failed = {s.id for s in self.steps if s.status == StepStatus.FAILED}

        ready = []
        for step in self.steps:
            if step.status not in [StepStatus.PENDING, StepStatus.BLOCKED]:
                continue

            # Check dependencies
            deps_met = True
            should_skip = False

            for dep_id in step.depends_on:
                if dep_id in failed:
                    if step.skip_on_failure:
                        should_skip = True
                        break
                    else:
                        deps_met = False
                        break
                elif dep_id not in completed:
                    deps_met = False
                    break

            if should_skip:
                step.status = StepStatus.SKIPPED
            elif deps_met:
                step.status = StepStatus.READY
                ready.append(step)
            else:
                step.status = StepStatus.BLOCKED

        return ready

    def get_next_step(self) -> PlanStep | None:
        """Get the next step to execute."""
        ready = self.get_ready_steps()
        return ready[0] if ready else None

    def is_complete(self) -> bool:
        """Check if all steps are complete."""
        for step in self.steps:
            if step.status not in [StepStatus.COMPLETED, StepStatus.SKIPPED]:
                return False
        return True

    def has_failed(self) -> bool:
        """Check if any required step has failed."""
        for step in self.steps:
            if step.status == StepStatus.FAILED and not step.skip_on_failure:
                return True
        return False

    def get_progress(self) -> dict[str, Any]:
        """Get execution progress."""
        total = len(self.steps)
        completed = sum(1 for s in self.steps if s.status == StepStatus.COMPLETED)
        failed = sum(1 for s in self.steps if s.status == StepStatus.FAILED)
        skipped = sum(1 for s in self.steps if s.status == StepStatus.SKIPPED)
        running = sum(1 for s in self.steps if s.status == StepStatus.RUNNING)
        pending = total - completed - failed - skipped - running

        return {
            "total": total,
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "running": running,
            "pending": pending,
            "percentage": (completed + skipped) / total * 100 if total > 0 else 0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "context": self.context,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Plan":
        plan = cls(
            id=data["id"],
            name=data["name"],
            goal=data["goal"],
            steps=[PlanStep.from_dict(s) for s in data.get("steps", [])],
            status=PlanStatus(data.get("status", "draft")),
            context=data.get("context", {}),
            tags=data.get("tags", []),
        )
        plan.created_at = datetime.fromisoformat(data["created_at"])
        if data.get("started_at"):
            plan.started_at = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            plan.completed_at = datetime.fromisoformat(data["completed_at"])
        return plan

    def __str__(self) -> str:
        """Get human-readable plan summary."""
        lines = [f"Plan: {self.name}", f"Goal: {self.goal}", "Steps:"]
        for step in self.steps:
            status_icon = {
                StepStatus.PENDING: "○",
                StepStatus.BLOCKED: "⊘",
                StepStatus.READY: "◎",
                StepStatus.RUNNING: "●",
                StepStatus.COMPLETED: "✓",
                StepStatus.FAILED: "✗",
                StepStatus.SKIPPED: "○",
            }.get(step.status, "?")
            lines.append(f"  {status_icon} {step.id}: {step.name}")
        return "\n".join(lines)


# Type for step execution callback
StepExecutor = Callable[[PlanStep, dict[str, Any]], Awaitable[str]]


class Planner:
    """Multi-step task planner and executor.

    Handles:
    - Task decomposition into steps
    - Dependency tracking
    - Sequential/parallel execution
    - Progress tracking

    Example:
        planner = Planner()

        # Create a plan
        plan = await planner.create_plan(
            goal="Set up a new Python project",
            context={"project_name": "myproject"}
        )

        # Or manually build a plan
        plan = planner.new_plan("deploy_app", "Deploy application to production")
        plan.add_step("backup", "Backup database", "Run database backup")
        plan.add_step("build", "Build application", "Build production bundle")
        plan.add_step("deploy", "Deploy to servers", "Deploy built app", depends_on=["build"])
        plan.add_step("verify", "Verify deployment", "Check health endpoints", depends_on=["deploy"])

        # Execute the plan
        await planner.execute(plan, step_executor=my_executor)
    """

    def __init__(
        self,
        storage_path: Path | str | None = None,
        llm_planner: Callable[[str, dict[str, Any]], Awaitable[list[dict]]] | None = None,
    ):
        """Initialize planner.

        Args:
            storage_path: Path to persist plans
            llm_planner: Optional LLM-based planning function
        """
        self._storage_path = Path(storage_path) if storage_path else None
        self._llm_planner = llm_planner
        self._plans: dict[str, Plan] = {}

        if self._storage_path:
            self._load_plans()

    def new_plan(self, name: str, goal: str, context: dict[str, Any] | None = None) -> Plan:
        """Create a new empty plan.

        Args:
            name: Plan name
            goal: What the plan accomplishes
            context: Initial context

        Returns:
            New plan
        """
        plan_id = hashlib.sha256(f"{name}:{datetime.now().isoformat()}".encode()).hexdigest()[:12]

        plan = Plan(
            id=plan_id,
            name=name,
            goal=goal,
            context=context or {},
        )

        self._plans[plan_id] = plan
        return plan

    async def create_plan(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> Plan:
        """Create a plan using LLM decomposition.

        Args:
            goal: Task to accomplish
            context: Context information
            name: Optional plan name

        Returns:
            Generated plan
        """
        if not self._llm_planner:
            raise RuntimeError("LLM planner not configured")

        # Generate steps via LLM
        steps_data = await self._llm_planner(goal, context or {})

        # Create plan
        plan_name = name or f"plan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        plan = self.new_plan(plan_name, goal, context)

        # Add steps
        step_id_map: dict[int, str] = {}  # Map original indices to step IDs

        for i, step_data in enumerate(steps_data):
            # Handle dependencies (may reference by index)
            depends_on = []
            for dep in step_data.get("depends_on", []):
                if isinstance(dep, int) and dep in step_id_map:
                    depends_on.append(step_id_map[dep])
                elif isinstance(dep, str):
                    depends_on.append(dep)

            step = plan.add_step(
                name=step_data.get("name", f"Step {i + 1}"),
                description=step_data.get("description", ""),
                action=step_data.get("action", step_data.get("description", "")),
                action_type=step_data.get("action_type", "prompt"),
                action_args=step_data.get("action_args", {}),
                depends_on=depends_on,
            )

            step_id_map[i] = step.id

        plan.status = PlanStatus.READY
        self._save_plans()

        logger.info(f"Created plan '{plan.name}' with {len(plan.steps)} steps")
        return plan

    async def execute(
        self,
        plan: Plan,
        step_executor: StepExecutor,
        parallel: bool = False,
        on_step_complete: Callable[[PlanStep], Awaitable[None]] | None = None,
    ) -> Plan:
        """Execute a plan.

        Args:
            plan: Plan to execute
            step_executor: Function to execute each step
            parallel: Execute independent steps in parallel
            on_step_complete: Callback after each step

        Returns:
            Updated plan
        """
        plan.status = PlanStatus.RUNNING
        plan.started_at = datetime.now()

        logger.info(f"Executing plan: {plan.name}")

        while not plan.is_complete() and not plan.has_failed():
            ready_steps = plan.get_ready_steps()

            if not ready_steps:
                # No steps ready, but plan not complete - deadlock or all blocked
                logger.warning("No ready steps but plan incomplete")
                break

            if parallel and len(ready_steps) > 1:
                # Execute ready steps in parallel
                tasks = [
                    self._execute_step(step, plan, step_executor, on_step_complete)
                    for step in ready_steps
                ]
                await asyncio.gather(*tasks)
            else:
                # Execute sequentially
                for step in ready_steps:
                    await self._execute_step(step, plan, step_executor, on_step_complete)

                    # Check for failure after each step
                    if plan.has_failed():
                        break

            self._save_plans()

        # Finalize plan status
        plan.completed_at = datetime.now()
        if plan.has_failed():
            plan.status = PlanStatus.FAILED
        elif plan.is_complete():
            plan.status = PlanStatus.COMPLETED
        else:
            plan.status = PlanStatus.FAILED  # Incomplete due to deadlock

        self._save_plans()

        progress = plan.get_progress()
        logger.info(
            f"Plan '{plan.name}' {plan.status.value}: "
            f"{progress['completed']}/{progress['total']} steps completed"
        )

        return plan

    async def _execute_step(
        self,
        step: PlanStep,
        plan: Plan,
        executor: StepExecutor,
        on_complete: Callable[[PlanStep], Awaitable[None]] | None,
    ) -> None:
        """Execute a single step."""
        step.status = StepStatus.RUNNING
        step.started_at = datetime.now()
        step.attempts += 1

        logger.info(f"Executing step: {step.name} (attempt {step.attempts})")

        try:
            # Execute with plan context
            result = await executor(step, plan.context)

            step.result = result
            step.status = StepStatus.COMPLETED
            step.completed_at = datetime.now()

            # Update context with step result
            plan.context[f"{step.id}_result"] = result

            logger.info(f"Step '{step.name}' completed")

        except Exception as e:
            logger.error(f"Step '{step.name}' failed: {e}")
            step.error = str(e)
            step.status = StepStatus.FAILED
            step.completed_at = datetime.now()

            # Check for retry
            if step.can_retry():
                logger.info(f"Step '{step.name}' will be retried")
                step.status = StepStatus.PENDING

        if on_complete:
            await on_complete(step)

    def get_plan(self, plan_id: str) -> Plan | None:
        """Get plan by ID."""
        return self._plans.get(plan_id)

    def list_plans(
        self,
        status: PlanStatus | None = None,
        tags: list[str] | None = None,
    ) -> list[Plan]:
        """List plans.

        Args:
            status: Filter by status
            tags: Filter by tags

        Returns:
            List of plans
        """
        plans = list(self._plans.values())

        if status:
            plans = [p for p in plans if p.status == status]

        if tags:
            plans = [p for p in plans if any(t in p.tags for t in tags)]

        return plans

    def delete_plan(self, plan_id: str) -> bool:
        """Delete a plan."""
        if plan_id in self._plans:
            del self._plans[plan_id]
            self._save_plans()
            return True
        return False

    def _save_plans(self) -> None:
        """Save plans to storage."""
        if not self._storage_path:
            return

        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            data = {plan_id: plan.to_dict() for plan_id, plan in self._plans.items()}
            self._storage_path.write_text(json.dumps(data, indent=2))
        except Exception as e:
            logger.error(f"Failed to save plans: {e}")

    def _load_plans(self) -> None:
        """Load plans from storage."""
        if not self._storage_path or not self._storage_path.exists():
            return

        try:
            data = json.loads(self._storage_path.read_text())
            for plan_id, plan_data in data.items():
                self._plans[plan_id] = Plan.from_dict(plan_data)
            logger.info(f"Loaded {len(self._plans)} plans")
        except Exception as e:
            logger.error(f"Failed to load plans: {e}")


# Utility function to create a simple plan from a list of actions
def create_sequential_plan(
    name: str,
    goal: str,
    actions: list[tuple[str, str]],  # List of (name, action) tuples
) -> Plan:
    """Create a simple sequential plan.

    Args:
        name: Plan name
        goal: Plan goal
        actions: List of (step_name, action) tuples

    Returns:
        Plan with sequential steps
    """
    plan_id = hashlib.sha256(f"{name}:{datetime.now().isoformat()}".encode()).hexdigest()[:12]

    plan = Plan(id=plan_id, name=name, goal=goal)

    prev_id: str | None = None
    for step_name, action in actions:
        step = plan.add_step(
            name=step_name,
            description=action,
            action=action,
            depends_on=[prev_id] if prev_id else [],
        )
        prev_id = step.id

    plan.status = PlanStatus.READY
    return plan
