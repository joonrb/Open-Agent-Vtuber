"""Self-correction system for retrying failed actions with different approaches.

Provides strategies to recover from failures by:
- Retrying with modified parameters
- Trying alternative approaches
- Asking for help when stuck
"""

from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Awaitable
from pathlib import Path

logger = logging.getLogger(__name__)


class ExecutionStatus(Enum):
    """Status of an execution attempt."""
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass
class ExecutionResult:
    """Result of executing an action."""
    status: ExecutionStatus
    result: Any = None
    error: str | None = None
    duration: float = 0.0
    attempt: int = 1
    strategy_used: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status == ExecutionStatus.SUCCESS

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "result": str(self.result) if self.result else None,
            "error": self.error,
            "duration": self.duration,
            "attempt": self.attempt,
            "strategy_used": self.strategy_used,
            "metadata": self.metadata,
        }


@dataclass
class FailureContext:
    """Context about a failure for correction strategies."""
    action: str
    action_type: str
    arguments: dict[str, Any]
    error: str
    error_type: str
    attempts: list[ExecutionResult]
    context: dict[str, Any]

    def get_last_result(self) -> ExecutionResult | None:
        return self.attempts[-1] if self.attempts else None

    def get_attempt_count(self) -> int:
        return len(self.attempts)

    def get_all_errors(self) -> list[str]:
        return [a.error for a in self.attempts if a.error]


class CorrectionStrategy(ABC):
    """Base class for correction strategies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy name."""
        pass

    @property
    def priority(self) -> int:
        """Priority (higher = try first)."""
        return 0

    @abstractmethod
    def can_handle(self, failure: FailureContext) -> bool:
        """Check if this strategy can handle the failure.

        Args:
            failure: Failure context

        Returns:
            True if strategy is applicable
        """
        pass

    @abstractmethod
    async def suggest_correction(
        self,
        failure: FailureContext,
    ) -> tuple[str, dict[str, Any]] | None:
        """Suggest a correction.

        Args:
            failure: Failure context

        Returns:
            Tuple of (modified_action, modified_args) or None
        """
        pass


class RetryWithModification(CorrectionStrategy):
    """Retry with modified parameters based on error patterns.

    Analyzes errors and suggests parameter modifications:
    - Timeout errors: Increase timeout
    - Rate limit errors: Add delay, reduce batch size
    - Permission errors: Suggest alternative path
    - Format errors: Fix input format
    """

    ERROR_PATTERNS = {
        "timeout": ["timeout", "timed out", "deadline exceeded"],
        "rate_limit": ["rate limit", "too many requests", "429", "throttl"],
        "permission": ["permission denied", "access denied", "forbidden", "403"],
        "not_found": ["not found", "404", "does not exist", "no such file"],
        "format": ["invalid format", "parse error", "syntax error", "invalid json"],
        "memory": ["out of memory", "memory error", "oom"],
        "connection": ["connection refused", "connection reset", "network error"],
    }

    @property
    def name(self) -> str:
        return "retry_with_modification"

    @property
    def priority(self) -> int:
        return 100

    def can_handle(self, failure: FailureContext) -> bool:
        """Can handle most transient and recoverable errors."""
        error_lower = failure.error.lower()

        # Check for known patterns
        for pattern_list in self.ERROR_PATTERNS.values():
            if any(p in error_lower for p in pattern_list):
                return True

        # Also handle if we haven't tried too many times
        return failure.get_attempt_count() < 3

    def _classify_error(self, error: str) -> str | None:
        """Classify error into category."""
        error_lower = error.lower()
        for category, patterns in self.ERROR_PATTERNS.items():
            if any(p in error_lower for p in patterns):
                return category
        return None

    async def suggest_correction(
        self,
        failure: FailureContext,
    ) -> tuple[str, dict[str, Any]] | None:
        error_type = self._classify_error(failure.error)
        args = failure.arguments.copy()

        if error_type == "timeout":
            # Increase timeout
            current_timeout = args.get("timeout", 30)
            args["timeout"] = min(current_timeout * 2, 300)
            logger.info(f"Increasing timeout to {args['timeout']}s")
            return failure.action, args

        elif error_type == "rate_limit":
            # Add delay and reduce batch
            args["delay"] = args.get("delay", 0) + 5
            if "batch_size" in args:
                args["batch_size"] = max(1, args["batch_size"] // 2)
            logger.info("Adding delay and reducing batch size for rate limit")
            return failure.action, args

        elif error_type == "connection":
            # Just retry with delay
            args["_retry_delay"] = 5
            logger.info("Retrying after connection error")
            return failure.action, args

        elif error_type == "not_found":
            # Can't really fix this automatically
            return None

        elif error_type == "permission":
            # Can't fix permissions automatically
            return None

        elif error_type == "format":
            # Try to fix common format issues
            if "input" in args and isinstance(args["input"], str):
                # Try stripping whitespace
                args["input"] = args["input"].strip()
                return failure.action, args
            return None

        else:
            # Generic retry
            logger.info("Attempting generic retry")
            return failure.action, args


class AlternativeApproach(CorrectionStrategy):
    """Try alternative approaches to achieve the same goal.

    Maps actions to alternatives:
    - HTTP GET fails -> try with different client
    - File read fails -> try different encoding
    - API call fails -> try alternative API
    """

    # Map of action types to alternatives
    ALTERNATIVES: dict[str, list[dict[str, Any]]] = {
        "web_fetch": [
            {"action": "web_fetch", "args": {"headers": {"User-Agent": "Mozilla/5.0"}}},
            {"action": "web_fetch", "args": {"follow_redirects": True}},
        ],
        "file_read": [
            {"action": "file_read", "args": {"encoding": "utf-8"}},
            {"action": "file_read", "args": {"encoding": "latin-1"}},
            {"action": "file_read", "args": {"binary": True}},
        ],
        "shell": [
            {"action": "shell", "args": {"shell": "bash"}},
            {"action": "shell", "args": {"shell": "sh"}},
        ],
    }

    @property
    def name(self) -> str:
        return "alternative_approach"

    @property
    def priority(self) -> int:
        return 50

    def can_handle(self, failure: FailureContext) -> bool:
        """Can handle if alternatives exist."""
        return failure.action_type in self.ALTERNATIVES

    async def suggest_correction(
        self,
        failure: FailureContext,
    ) -> tuple[str, dict[str, Any]] | None:
        alternatives = self.ALTERNATIVES.get(failure.action_type, [])

        # Find an alternative we haven't tried
        tried_configs = [
            (a.strategy_used, json.dumps(a.metadata.get("args", {}), sort_keys=True))
            for a in failure.attempts
        ]

        for alt in alternatives:
            config_key = (self.name, json.dumps(alt["args"], sort_keys=True))
            if config_key not in tried_configs:
                # Merge alternative args with original
                new_args = failure.arguments.copy()
                new_args.update(alt["args"])
                logger.info(f"Trying alternative: {alt['action']} with {alt['args']}")
                return alt["action"], new_args

        return None


class AskForHelp(CorrectionStrategy):
    """Last resort: ask for human help.

    When all automatic strategies fail, prepare a help request
    with full context about what was attempted.
    """

    @property
    def name(self) -> str:
        return "ask_for_help"

    @property
    def priority(self) -> int:
        return -100  # Lowest priority

    def can_handle(self, failure: FailureContext) -> bool:
        """Always can handle as last resort."""
        return True

    async def suggest_correction(
        self,
        failure: FailureContext,
    ) -> tuple[str, dict[str, Any]] | None:
        """Generate help request."""
        help_message = self._format_help_request(failure)

        return "request_help", {
            "message": help_message,
            "failure_context": failure,
        }

    def _format_help_request(self, failure: FailureContext) -> str:
        """Format a help request message."""
        lines = [
            "I need help with an action that keeps failing.",
            "",
            f"**Action:** {failure.action}",
            f"**Type:** {failure.action_type}",
            "",
            "**Arguments:**",
            json.dumps(failure.arguments, indent=2),
            "",
            "**Attempts and Errors:**",
        ]

        for i, attempt in enumerate(failure.attempts, 1):
            lines.append(f"{i}. {attempt.strategy_used or 'initial'}: {attempt.error}")

        lines.extend([
            "",
            "What should I try next?",
        ])

        return "\n".join(lines)


# Type for action executor
ActionExecutor = Callable[[str, dict[str, Any]], Awaitable[Any]]


class SelfCorrection:
    """Self-correction system that retries failed actions with different strategies.

    Example:
        correction = SelfCorrection()

        # Execute with auto-correction
        result = await correction.execute_with_correction(
            action="fetch_url",
            action_type="web_fetch",
            arguments={"url": "https://example.com"},
            executor=my_executor,
        )

        if result.succeeded:
            print(f"Success: {result.result}")
        else:
            print(f"All attempts failed: {result.error}")
    """

    def __init__(
        self,
        max_attempts: int = 5,
        strategies: list[CorrectionStrategy] | None = None,
        on_correction: Callable[[FailureContext, str], Awaitable[None]] | None = None,
        llm_corrector: Callable[[FailureContext], Awaitable[tuple[str, dict[str, Any]] | None]] | None = None,
    ):
        """Initialize self-correction system.

        Args:
            max_attempts: Maximum correction attempts
            strategies: Custom strategies (default strategies used if None)
            on_correction: Callback when correction is attempted
            llm_corrector: Optional LLM-based correction function
        """
        self.max_attempts = max_attempts
        self.on_correction = on_correction
        self.llm_corrector = llm_corrector

        # Initialize strategies
        if strategies:
            self.strategies = strategies
        else:
            self.strategies = [
                RetryWithModification(),
                AlternativeApproach(),
                AskForHelp(),
            ]

        # Sort by priority (highest first)
        self.strategies.sort(key=lambda s: s.priority, reverse=True)

    async def execute_with_correction(
        self,
        action: str,
        action_type: str,
        arguments: dict[str, Any],
        executor: ActionExecutor,
        context: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute an action with automatic correction on failure.

        Args:
            action: Action to execute
            action_type: Type of action
            arguments: Action arguments
            executor: Function to execute the action
            context: Additional context
            timeout: Execution timeout per attempt

        Returns:
            Final execution result
        """
        attempts: list[ExecutionResult] = []
        current_action = action
        current_args = arguments.copy()

        for attempt_num in range(1, self.max_attempts + 1):
            logger.info(f"Attempt {attempt_num}: {current_action}")

            # Execute the action
            result = await self._execute_attempt(
                current_action,
                current_args,
                executor,
                attempt_num,
                timeout,
            )

            attempts.append(result)

            if result.succeeded:
                logger.info(f"Action succeeded on attempt {attempt_num}")
                return result

            # Create failure context
            failure = FailureContext(
                action=current_action,
                action_type=action_type,
                arguments=current_args,
                error=result.error or "Unknown error",
                error_type=result.status.value,
                attempts=attempts,
                context=context or {},
            )

            # Try to find a correction
            correction = await self._find_correction(failure)

            if correction is None:
                logger.warning(f"No correction available after {attempt_num} attempts")
                break

            strategy_name, (new_action, new_args) = correction

            # Notify about correction
            if self.on_correction:
                await self.on_correction(failure, strategy_name)

            # Apply correction
            current_action = new_action
            current_args = new_args

            # Handle special retry delay
            if "_retry_delay" in current_args:
                delay = current_args.pop("_retry_delay")
                await asyncio.sleep(delay)

            logger.info(f"Applying correction: {strategy_name}")

        # All attempts failed
        final_result = attempts[-1] if attempts else ExecutionResult(
            status=ExecutionStatus.ERROR,
            error="No execution attempts made",
        )

        final_result.metadata["all_attempts"] = len(attempts)
        final_result.metadata["strategies_tried"] = list(set(
            a.strategy_used for a in attempts if a.strategy_used
        ))

        return final_result

    async def _execute_attempt(
        self,
        action: str,
        arguments: dict[str, Any],
        executor: ActionExecutor,
        attempt: int,
        timeout: float | None,
    ) -> ExecutionResult:
        """Execute a single attempt."""
        start_time = datetime.now()

        try:
            if timeout:
                result = await asyncio.wait_for(
                    executor(action, arguments),
                    timeout=timeout,
                )
            else:
                result = await executor(action, arguments)

            duration = (datetime.now() - start_time).total_seconds()

            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                result=result,
                duration=duration,
                attempt=attempt,
            )

        except asyncio.TimeoutError:
            duration = (datetime.now() - start_time).total_seconds()
            return ExecutionResult(
                status=ExecutionStatus.TIMEOUT,
                error=f"Execution timed out after {timeout}s",
                duration=duration,
                attempt=attempt,
            )

        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            return ExecutionResult(
                status=ExecutionStatus.ERROR,
                error=str(e),
                duration=duration,
                attempt=attempt,
                metadata={"exception_type": type(e).__name__},
            )

    async def _find_correction(
        self,
        failure: FailureContext,
    ) -> tuple[str, tuple[str, dict[str, Any]]] | None:
        """Find an applicable correction strategy.

        Returns:
            Tuple of (strategy_name, (action, args)) or None
        """
        # First try LLM corrector if available
        if self.llm_corrector:
            try:
                llm_correction = await self.llm_corrector(failure)
                if llm_correction:
                    return ("llm_corrector", llm_correction)
            except Exception as e:
                logger.warning(f"LLM corrector failed: {e}")

        # Try each strategy
        for strategy in self.strategies:
            if strategy.can_handle(failure):
                try:
                    correction = await strategy.suggest_correction(failure)
                    if correction:
                        return (strategy.name, correction)
                except Exception as e:
                    logger.warning(f"Strategy {strategy.name} failed: {e}")

        return None

    def add_strategy(self, strategy: CorrectionStrategy) -> None:
        """Add a correction strategy.

        Args:
            strategy: Strategy to add
        """
        self.strategies.append(strategy)
        self.strategies.sort(key=lambda s: s.priority, reverse=True)

    def remove_strategy(self, name: str) -> bool:
        """Remove a strategy by name.

        Args:
            name: Strategy name

        Returns:
            True if removed
        """
        for i, s in enumerate(self.strategies):
            if s.name == name:
                del self.strategies[i]
                return True
        return False


# Convenience function for simple retry with backoff
async def retry_with_backoff(
    func: Callable[[], Awaitable[Any]],
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential: bool = True,
) -> Any:
    """Retry a function with exponential backoff.

    Args:
        func: Async function to retry
        max_attempts: Maximum attempts
        base_delay: Initial delay between attempts
        max_delay: Maximum delay
        exponential: Use exponential backoff

    Returns:
        Function result

    Raises:
        Last exception if all attempts fail
    """
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            return await func()
        except Exception as e:
            last_error = e
            logger.warning(f"Attempt {attempt} failed: {e}")

            if attempt < max_attempts:
                if exponential:
                    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
                else:
                    delay = base_delay

                await asyncio.sleep(delay)

    raise last_error
