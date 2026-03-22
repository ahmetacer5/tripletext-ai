"""
Accounting Agent v3 - Coordinator-based Architecture
- Task classification before execution
- Smart caching
- Structured data extraction
- Coordinator-based workflow execution with sub-agents
"""

import logging
import os
from typing import Optional
from datetime import date

import anthropic
from .tripletex_client import TripletexClient
from .classifier import classify_task, TaskClassification
from .extractor import extract_data, ExtractedData
from .cache import TripletexCache

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")


class AccountingAgentV3:
    """Improved agent with coordinator-based execution."""

    def __init__(self, client: TripletexClient):
        self.client = client
        self.anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.cache = TripletexCache()
        self.files = []
        self.today = date.today().isoformat()
        self._coordinator = None

    def _init_coordinator(self):
        """Initialize coordinator with all sub-agents."""
        from .agents import (
            CoordinatorAgent,
            EntityAgent,
            InvoiceAgent,
            VoucherAgent,
            EmployeeAgent,
            ProjectAgent,
            LLMFallbackAgent,
            ExecutionContext
        )

        self._coordinator = CoordinatorAgent(
            client=self.client,
            cache=self.cache,
            anthropic_client=self.anthropic,
            max_parallel=3
        )

        # Create placeholder context (will be set properly during execution)
        placeholder_context = ExecutionContext(
            client=self.client,
            cache=self.cache,
            extracted_data=None,
            classification=None,
            today=self.today
        )

        # Register sub-agents
        self._coordinator.register_agent(EntityAgent(placeholder_context))
        self._coordinator.register_agent(InvoiceAgent(placeholder_context))
        self._coordinator.register_agent(VoucherAgent(placeholder_context))
        self._coordinator.register_agent(EmployeeAgent(placeholder_context))
        self._coordinator.register_agent(ProjectAgent(placeholder_context))

        # Set LLM fallback
        self._coordinator.set_fallback_agent(LLMFallbackAgent(placeholder_context))

        logger.info("Coordinator initialized with sub-agents")

    async def execute_task(self, prompt: str, files: list[dict] = None):
        """Execute task - use v2 LLM agent directly for reliability."""
        self.files = files or []

        # Initialize cache for context
        await self.cache.initialize(self.client)

        # Use v2 agent directly - more reliable than coordinator
        await self._execute_generic(prompt, None)

    async def _execute_generic(self, prompt: str, classification: TaskClassification):
        """Fallback to LLM-driven execution for complex/unknown tasks."""
        logger.info("Executing with generic LLM-driven approach")

        # Import v2 agent for fallback
        from .agent_v2 import AccountingAgentV2
        v2_agent = AccountingAgentV2(self.client)
        v2_agent.files = self.files
        v2_agent._context_cache = {
            "employee_id": self.cache.employee_id,
            "company_id": self.cache.company_id,
            "vat_account_id": self.cache.account_2710,  # For auto-fixing supplier invoices
            "bank_account_id": self.cache.account_1920,
            "vat_25_type_id": self.cache.vat_types.get(25, {}).get("id"),  # For bank/card expenses
        }
        await v2_agent.execute_task(prompt, self.files)
