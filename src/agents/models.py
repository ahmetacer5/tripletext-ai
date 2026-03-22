"""
Data models for the coordinator agent system.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class StepStatus(Enum):
    """Status of a step in the execution plan."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class StepType(Enum):
    """Types of executable steps."""
    # Entity creation
    CREATE_CUSTOMER = "create_customer"
    CREATE_SUPPLIER = "create_supplier"
    CREATE_EMPLOYEE = "create_employee"
    CREATE_PRODUCT = "create_product"
    CREATE_PROJECT = "create_project"
    CREATE_DEPARTMENT = "create_department"
    CREATE_ACTIVITY = "create_activity"

    # Transactions
    CREATE_ORDER = "create_order"
    INVOICE_ORDER = "invoice_order"
    CREATE_VOUCHER = "create_voucher"
    REGISTER_PAYMENT = "register_payment"
    CREATE_CREDIT_NOTE = "create_credit_note"

    # Timesheet/Travel
    LOG_TIMESHEET = "log_timesheet"
    CREATE_TRAVEL_EXPENSE = "create_travel_expense"
    ADD_TRAVEL_COST = "add_travel_cost"
    ADD_PER_DIEM = "add_per_diem"
    DELIVER_TRAVEL = "deliver_travel"

    # Analysis
    QUERY_LEDGER = "query_ledger"
    ANALYZE_DATA = "analyze_data"

    # Generic
    GENERIC_API = "generic_api"
    LLM_DRIVEN = "llm_driven"


@dataclass
class Step:
    """A single executable step in a plan."""
    id: str
    step_type: StepType
    description: str

    # Input data for execution
    input_data: dict = field(default_factory=dict)

    # Dependencies (step IDs that must complete first)
    depends_on: list[str] = field(default_factory=list)

    # Execution state
    status: StepStatus = StepStatus.PENDING

    # Output reference key (e.g., "customer_id" for later steps)
    output_key: Optional[str] = None

    # Which sub-agent should handle this
    agent_type: Optional[str] = None

    # Priority (higher = execute first among ready steps)
    priority: int = 0


@dataclass
class StepResult:
    """Result of executing a step."""
    step_id: str
    success: bool

    # Created entity info
    created_id: Optional[int] = None
    created_type: Optional[str] = None

    # Full API response
    response: Optional[dict] = None

    # Error info if failed
    error: Optional[str] = None
    error_code: Optional[str] = None

    # Timing
    duration_ms: Optional[int] = None


@dataclass
class Plan:
    """Execution plan with steps and dependencies."""
    id: str
    task_type: str
    description: str

    steps: list[Step] = field(default_factory=list)

    # Created during execution - tracks all entities created
    created_entities: dict[str, int] = field(default_factory=dict)

    # Step results indexed by step_id
    results: dict[str, StepResult] = field(default_factory=dict)

    # Plan status
    status: str = "pending"  # pending, executing, completed, partial_failure, failed

    # Metadata
    estimated_steps: int = 0
    completed_steps: int = 0
    failed_steps: int = 0

    def get_ready_steps(self) -> list[Step]:
        """Get steps whose dependencies are all completed successfully."""
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue

            # Check all dependencies are completed successfully
            deps_satisfied = all(
                self.results.get(dep_id, StepResult(dep_id, False)).success
                for dep_id in step.depends_on
            )

            if deps_satisfied:
                ready.append(step)

        # Sort by priority (descending)
        return sorted(ready, key=lambda s: s.priority, reverse=True)

    def resolve_references(self, step: Step) -> dict:
        """Replace {{ref:output_key}} references in input_data with actual values."""
        return self._resolve_dict(step.input_data)

    def _resolve_dict(self, d: dict) -> dict:
        """Recursively resolve references in a dict."""
        resolved = {}
        for k, v in d.items():
            if isinstance(v, str) and v.startswith("{{ref:") and v.endswith("}}"):
                ref_key = v[6:-2]  # Extract key name
                resolved[k] = self.created_entities.get(ref_key)
            elif isinstance(v, dict):
                resolved[k] = self._resolve_dict(v)
            elif isinstance(v, list):
                resolved[k] = [
                    self._resolve_dict(item) if isinstance(item, dict) else item
                    for item in v
                ]
            else:
                resolved[k] = v
        return resolved


@dataclass
class ExecutionContext:
    """Shared context across all sub-agents during execution."""
    client: Any  # TripletexClient
    cache: Any   # TripletexCache
    extracted_data: Any  # ExtractedData
    classification: Any  # TaskClassification
    files: list[dict] = field(default_factory=list)
    today: str = ""

    # LLM client for agents that need it
    anthropic: Optional[Any] = None
