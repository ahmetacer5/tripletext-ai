"""
Base class for specialized sub-agents.
"""

from abc import ABC, abstractmethod
from typing import Optional

from .models import Step, StepResult, ExecutionContext


class BaseSubAgent(ABC):
    """Base class for all specialized sub-agents."""

    # Agent identifier
    agent_type: str = "base"

    # Step types this agent can handle
    supported_steps: list[str] = []

    def __init__(self, context: ExecutionContext = None):
        self._context = context

    @property
    def context(self) -> ExecutionContext:
        return self._context

    @context.setter
    def context(self, ctx: ExecutionContext):
        self._context = ctx

    @property
    def client(self):
        """Convenience accessor for Tripletex client."""
        return self._context.client if self._context else None

    @property
    def cache(self):
        """Convenience accessor for cache."""
        return self._context.cache if self._context else None

    @abstractmethod
    async def execute_step(self, step: Step, resolved_inputs: dict) -> StepResult:
        """
        Execute a single step. Must be implemented by subclasses.

        Args:
            step: The step to execute
            resolved_inputs: Input data with all {{ref:...}} references resolved

        Returns:
            StepResult with success status and any created entity IDs
        """
        pass

    def can_handle(self, step: Step) -> bool:
        """Check if this agent can handle the given step type."""
        return step.step_type.value in self.supported_steps

    async def validate_inputs(self, step: Step, resolved_inputs: dict) -> Optional[str]:
        """
        Validate step inputs before execution.

        Args:
            step: The step to validate
            resolved_inputs: Input data with references resolved

        Returns:
            Error message if validation fails, None if valid
        """
        return None

    async def on_success(self, step: Step, result: StepResult):
        """Hook called after successful step execution."""
        pass

    async def on_failure(self, step: Step, result: StepResult):
        """Hook called after failed step execution."""
        pass
