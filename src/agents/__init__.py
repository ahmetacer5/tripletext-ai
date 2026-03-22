"""
Agents module for Tripletex Accounting Agent.
Provides coordinator and specialized sub-agents for task execution.
"""

from .models import (
    StepStatus,
    StepType,
    Step,
    StepResult,
    Plan,
    ExecutionContext
)
from .base import BaseSubAgent
from .coordinator import CoordinatorAgent
from .entity_agent import EntityAgent
from .invoice_agent import InvoiceAgent
from .voucher_agent import VoucherAgent
from .employee_agent import EmployeeAgent
from .project_agent import ProjectAgent
from .llm_agent import LLMFallbackAgent

__all__ = [
    # Models
    "StepStatus",
    "StepType",
    "Step",
    "StepResult",
    "Plan",
    "ExecutionContext",
    # Base
    "BaseSubAgent",
    # Coordinator
    "CoordinatorAgent",
    # Sub-agents
    "EntityAgent",
    "InvoiceAgent",
    "VoucherAgent",
    "EmployeeAgent",
    "ProjectAgent",
    "LLMFallbackAgent"
]
