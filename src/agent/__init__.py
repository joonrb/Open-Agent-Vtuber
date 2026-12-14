"""Core agent module - loop, state, and execution."""

from .state import AgentState, StateChannel, StateManager
from .loop import AgentLoop, AgentLoopBuilder
from .tools_integration import (
    SkillsIntegration,
    skills_to_tools,
    create_tool_executor,
    setup_default_skills,
)

# Agent capabilities
from .capabilities import (
    # Scheduler
    Scheduler,
    ScheduledTask,
    TaskTrigger,
    CronTrigger,
    IntervalTrigger,
    OnceTrigger,
    # Monitor
    Monitor,
    Watcher,
    FileWatcher,
    APIWatcher,
    ConditionWatcher,
    WatchEvent,
    # Planner
    Planner,
    Plan,
    PlanStep,
    PlanStatus,
    StepStatus,
    # Self-correction
    SelfCorrection,
    CorrectionStrategy,
    RetryWithModification,
    AlternativeApproach,
    AskForHelp,
    ExecutionResult,
)

__all__ = [
    # Core
    "AgentState",
    "StateChannel",
    "StateManager",
    "AgentLoop",
    "AgentLoopBuilder",
    "SkillsIntegration",
    "skills_to_tools",
    "create_tool_executor",
    "setup_default_skills",
    # Scheduler
    "Scheduler",
    "ScheduledTask",
    "TaskTrigger",
    "CronTrigger",
    "IntervalTrigger",
    "OnceTrigger",
    # Monitor
    "Monitor",
    "Watcher",
    "FileWatcher",
    "APIWatcher",
    "ConditionWatcher",
    "WatchEvent",
    # Planner
    "Planner",
    "Plan",
    "PlanStep",
    "PlanStatus",
    "StepStatus",
    # Self-correction
    "SelfCorrection",
    "CorrectionStrategy",
    "RetryWithModification",
    "AlternativeApproach",
    "AskForHelp",
    "ExecutionResult",
]
