"""
Coordinator Agent - Orchestrates task execution via sub-agents.
"""

import asyncio
import logging
import time
import uuid
from typing import Optional
from datetime import date

from .base import BaseSubAgent
from .models import (
    Plan, Step, StepResult, StepStatus, StepType, ExecutionContext
)

logger = logging.getLogger(__name__)


class CoordinatorAgent:
    """
    Orchestrates task execution by:
    1. Analyzing tasks and creating execution plans
    2. Delegating steps to specialized sub-agents
    3. Managing parallel execution of independent steps
    4. Handling failures and partial completions
    """

    def __init__(
        self,
        client,
        cache,
        anthropic_client=None,
        max_parallel: int = 3
    ):
        self.client = client
        self.cache = cache
        self.anthropic = anthropic_client
        self.max_parallel = max_parallel
        self.today = date.today().isoformat()

        # Registry of sub-agents
        self.sub_agents: dict[str, BaseSubAgent] = {}

        # Fallback agent for unhandled steps
        self.fallback_agent: Optional[BaseSubAgent] = None

    def register_agent(self, agent: BaseSubAgent):
        """Register a sub-agent for specific step types."""
        self.sub_agents[agent.agent_type] = agent
        logger.debug(f"Registered agent: {agent.agent_type}")

    def set_fallback_agent(self, agent: BaseSubAgent):
        """Set the fallback agent for unhandled steps."""
        self.fallback_agent = agent

    async def execute_task(
        self,
        prompt: str,
        classification,
        extracted,
        files: list[dict] = None
    ) -> Plan:
        """Main entry point - analyze, plan, and execute a task."""

        # Build execution context
        context = ExecutionContext(
            client=self.client,
            cache=self.cache,
            extracted_data=extracted,
            classification=classification,
            files=files or [],
            today=self.today,
            anthropic=self.anthropic
        )

        # Update sub-agents with context
        for agent in self.sub_agents.values():
            agent.context = context
        if self.fallback_agent:
            self.fallback_agent.context = context

        # Phase 1: Create execution plan
        plan = self._create_plan(prompt, classification, extracted)
        logger.info(f"Created plan '{plan.id}' with {len(plan.steps)} steps for {plan.task_type}")

        # Phase 2: Execute plan
        plan = await self._execute_plan(plan)

        return plan

    def _create_plan(self, prompt: str, classification, extracted) -> Plan:
        """Create execution plan based on task type and extracted data."""

        plan_id = str(uuid.uuid4())[:8]
        task_type = classification.task_type if classification else "generic"

        # Route to appropriate planner
        if task_type == "project_lifecycle":
            return self._plan_project_lifecycle(plan_id, extracted)
        elif task_type == "customer_invoice":
            return self._plan_customer_invoice(plan_id, extracted)
        elif task_type == "supplier_invoice":
            return self._plan_supplier_invoice(plan_id, extracted)
        elif task_type == "employee_create":
            return self._plan_employee_create(plan_id, extracted)
        elif task_type == "travel_expense":
            return self._plan_travel_expense(plan_id, extracted, prompt)
        elif task_type == "credit_note":
            return self._plan_generic(plan_id, prompt, classification)
        elif task_type == "ledger_analysis":
            return self._plan_generic(plan_id, prompt, classification)
        elif task_type == "bank_reconciliation":
            return self._plan_generic(plan_id, prompt, classification)
        else:
            # For unknown types, create single LLM-driven step
            return self._plan_generic(plan_id, prompt, classification)

    def _plan_project_lifecycle(self, plan_id: str, data) -> Plan:
        """Plan for full project lifecycle."""
        steps = []

        # Step 1: Create customer (if provided)
        customer_data = data.entities.get("customer", {}) if data.entities else {}
        if customer_data and customer_data.get("name"):
            steps.append(Step(
                id="s1_customer",
                step_type=StepType.CREATE_CUSTOMER,
                description=f"Create/find customer: {customer_data.get('name', 'Unknown')}",
                input_data=customer_data,
                output_key="customer_id",
                agent_type="entity",
                priority=10
            ))

        # Step 2: Create project (depends on customer if exists)
        project_data = data.project or data.entities.get("project", {}) if data.entities else {}
        project_name = project_data.get("name", "Project") if project_data else "Project"

        project_input = {
            "name": project_name,
            "is_internal": not bool(customer_data and customer_data.get("name"))
        }
        if customer_data and customer_data.get("name"):
            project_input["customer_id"] = "{{ref:customer_id}}"

        project_step = Step(
            id="s2_project",
            step_type=StepType.CREATE_PROJECT,
            description=f"Create project: {project_name}",
            input_data=project_input,
            depends_on=["s1_customer"] if customer_data and customer_data.get("name") else [],
            output_key="project_id",
            agent_type="project",
            priority=9
        )
        steps.append(project_step)

        # Step 3: Create activity (depends on project)
        steps.append(Step(
            id="s3_activity",
            step_type=StepType.CREATE_ACTIVITY,
            description="Create project activity",
            input_data={
                "project_id": "{{ref:project_id}}",
                "name": "Project Work"
            },
            depends_on=["s2_project"],
            output_key="activity_id",
            agent_type="project",
            priority=8
        ))

        # Step 4: Log timesheet entries (depends on activity)
        if data.timesheet_entries:
            for i, entry in enumerate(data.timesheet_entries):
                if entry and entry.get("hours"):
                    steps.append(Step(
                        id=f"s4_timesheet_{i}",
                        step_type=StepType.LOG_TIMESHEET,
                        description=f"Log {entry.get('hours', 0)}h for {entry.get('email', 'employee')}",
                        input_data={
                            "project_id": "{{ref:project_id}}",
                            "activity_id": "{{ref:activity_id}}",
                            "email": entry.get("email"),
                            "name": entry.get("name"),
                            "hours": entry.get("hours")
                        },
                        depends_on=["s3_activity"],
                        agent_type="project",
                        priority=7
                    ))

        # Step 5: Create supplier cost voucher (can run parallel with timesheet)
        supplier_cost = data.amounts.get("supplier_cost", 0) if data.amounts else 0
        supplier_data = data.entities.get("supplier", {}) if data.entities else {}
        if supplier_cost and supplier_data and supplier_data.get("name"):
            # First create/find supplier
            steps.append(Step(
                id="s5a_supplier",
                step_type=StepType.CREATE_SUPPLIER,
                description=f"Create/find supplier: {supplier_data.get('name', 'Supplier')}",
                input_data=supplier_data,
                depends_on=["s2_project"],
                output_key="supplier_id",
                agent_type="entity",
                priority=7
            ))

            # Then create voucher
            steps.append(Step(
                id="s5b_voucher",
                step_type=StepType.CREATE_VOUCHER,
                description=f"Create supplier cost voucher: {supplier_cost}",
                input_data={
                    "supplier_id": "{{ref:supplier_id}}",
                    "project_id": "{{ref:project_id}}",
                    "amount": supplier_cost,
                    "description": supplier_data.get("name", "Supplier cost"),
                    "voucher_type": "supplier_cost"
                },
                depends_on=["s5a_supplier"],
                output_key="voucher_id",
                agent_type="voucher",
                priority=6
            ))

        # Step 6: Create customer invoice (depends on project)
        if customer_data and customer_data.get("name"):
            invoice_amount = data.amounts.get("invoice_amount", 1000) if data.amounts else 1000

            steps.append(Step(
                id="s6a_product",
                step_type=StepType.CREATE_PRODUCT,
                description="Create/find product for invoicing",
                input_data={
                    "name": f"Services - {project_name}",
                    "price": invoice_amount
                },
                depends_on=["s2_project"],
                output_key="product_id",
                agent_type="entity",
                priority=5
            ))

            steps.append(Step(
                id="s6b_order",
                step_type=StepType.CREATE_ORDER,
                description="Create order for project invoice",
                input_data={
                    "customer_id": "{{ref:customer_id}}",
                    "product_id": "{{ref:product_id}}",
                    "project_id": "{{ref:project_id}}"
                },
                depends_on=["s6a_product"],
                output_key="order_id",
                agent_type="invoice",
                priority=4
            ))

            steps.append(Step(
                id="s6c_invoice",
                step_type=StepType.INVOICE_ORDER,
                description="Invoice the order",
                input_data={"order_id": "{{ref:order_id}}"},
                depends_on=["s6b_order"],
                output_key="invoice_id",
                agent_type="invoice",
                priority=3
            ))

        return Plan(
            id=plan_id,
            task_type="project_lifecycle",
            description="Full project lifecycle with timesheet and invoicing",
            steps=steps,
            estimated_steps=len(steps)
        )

    def _plan_customer_invoice(self, plan_id: str, data) -> Plan:
        """Plan for simple customer invoice."""
        steps = []

        customer_data = data.entities.get("customer", {}) if data.entities else {}
        product_data = data.entities.get("product", {}) if data.entities else {}

        # Create customer
        steps.append(Step(
            id="s1_customer",
            step_type=StepType.CREATE_CUSTOMER,
            description="Create/find customer",
            input_data=customer_data,
            output_key="customer_id",
            agent_type="entity",
            priority=10
        ))

        # Create product
        steps.append(Step(
            id="s2_product",
            step_type=StepType.CREATE_PRODUCT,
            description="Create/find product",
            input_data=product_data,
            output_key="product_id",
            agent_type="entity",
            priority=10
        ))

        # Create order (depends on both customer and product - can be parallel)
        steps.append(Step(
            id="s3_order",
            step_type=StepType.CREATE_ORDER,
            description="Create order",
            input_data={
                "customer_id": "{{ref:customer_id}}",
                "product_id": "{{ref:product_id}}",
                "quantity": product_data.get("quantity", 1) if product_data else 1
            },
            depends_on=["s1_customer", "s2_product"],
            output_key="order_id",
            agent_type="invoice",
            priority=5
        ))

        # Invoice order
        steps.append(Step(
            id="s4_invoice",
            step_type=StepType.INVOICE_ORDER,
            description="Invoice order",
            input_data={"order_id": "{{ref:order_id}}"},
            depends_on=["s3_order"],
            output_key="invoice_id",
            agent_type="invoice",
            priority=1
        ))

        return Plan(
            id=plan_id,
            task_type="customer_invoice",
            description="Customer invoice creation",
            steps=steps,
            estimated_steps=len(steps)
        )

    def _plan_supplier_invoice(self, plan_id: str, data) -> Plan:
        """Plan for supplier invoice with VAT."""
        steps = []

        supplier_data = data.entities.get("supplier", {}) if data.entities else {}
        gross = 0
        if data.amounts:
            gross = data.amounts.get("invoice_amount") or data.amounts.get("supplier_cost", 0)

        # Create supplier
        steps.append(Step(
            id="s1_supplier",
            step_type=StepType.CREATE_SUPPLIER,
            description="Create/find supplier",
            input_data=supplier_data,
            output_key="supplier_id",
            agent_type="entity",
            priority=10
        ))

        # Create 3-posting voucher with VAT
        steps.append(Step(
            id="s2_voucher",
            step_type=StepType.CREATE_VOUCHER,
            description=f"Create supplier invoice voucher with VAT ({gross} NOK)",
            input_data={
                "supplier_id": "{{ref:supplier_id}}",
                "gross_amount": gross,
                "voucher_type": "supplier_invoice_with_vat",
                "description": supplier_data.get("name", "Supplier invoice")
            },
            depends_on=["s1_supplier"],
            output_key="voucher_id",
            agent_type="voucher",
            priority=5
        ))

        return Plan(
            id=plan_id,
            task_type="supplier_invoice",
            description="Supplier invoice with VAT",
            steps=steps,
            estimated_steps=len(steps)
        )

    def _plan_employee_create(self, plan_id: str, data) -> Plan:
        """Plan for employee creation."""
        steps = []

        employees = data.entities.get("employees", []) if data.entities else []
        for i, emp in enumerate(employees):
            if not emp:
                continue

            # Create employee (includes employment creation)
            steps.append(Step(
                id=f"s{i+1}_employee",
                step_type=StepType.CREATE_EMPLOYEE,
                description=f"Create employee: {emp.get('name', 'Employee')}",
                input_data=emp,
                output_key=f"employee_{i}_id",
                agent_type="employee",
                priority=10 - i  # Earlier employees have higher priority
            ))

        return Plan(
            id=plan_id,
            task_type="employee_create",
            description="Employee creation",
            steps=steps,
            estimated_steps=len(steps)
        )

    def _plan_travel_expense(self, plan_id: str, data, prompt: str) -> Plan:
        """Plan for travel expense - uses LLM for complexity."""
        # Travel expenses are complex with many variants
        # Use LLM-driven approach
        return self._plan_generic(plan_id, prompt, None)

    def _plan_generic(self, plan_id: str, prompt: str, classification) -> Plan:
        """Create generic LLM-driven plan for unknown task types."""
        steps = [
            Step(
                id="s1_llm",
                step_type=StepType.LLM_DRIVEN,
                description="Execute with LLM-driven agent",
                input_data={"prompt": prompt},
                agent_type="llm_fallback",
                priority=10
            )
        ]

        task_type = classification.task_type if classification else "generic"

        return Plan(
            id=plan_id,
            task_type=task_type,
            description="LLM-driven execution",
            steps=steps,
            estimated_steps=1
        )

    async def _execute_plan(self, plan: Plan) -> Plan:
        """Execute a plan, running independent steps in parallel."""
        plan.status = "executing"

        while True:
            # Get steps ready to execute
            ready_steps = plan.get_ready_steps()

            if not ready_steps:
                # Check if we're done or stuck
                pending = [s for s in plan.steps if s.status == StepStatus.PENDING]
                if not pending:
                    break  # All done
                else:
                    # Steps are pending but blocked - likely due to failed dependencies
                    for step in pending:
                        step.status = StepStatus.SKIPPED
                        plan.results[step.id] = StepResult(
                            step_id=step.id,
                            success=False,
                            error="Skipped due to failed dependencies"
                        )
                    break

            # Execute ready steps (up to max_parallel)
            batch = ready_steps[:self.max_parallel]

            logger.info(f"Executing batch of {len(batch)} steps: {[s.id for s in batch]}")

            # Execute in parallel
            tasks = [self._execute_step(plan, step) for step in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results
            for step, result in zip(batch, results):
                if isinstance(result, Exception):
                    result = StepResult(
                        step_id=step.id,
                        success=False,
                        error=str(result)
                    )

                plan.results[step.id] = result

                if result.success:
                    step.status = StepStatus.COMPLETED
                    plan.completed_steps += 1

                    # Store created entity ID for reference resolution
                    if step.output_key and result.created_id:
                        plan.created_entities[step.output_key] = result.created_id
                        logger.info(f"Stored {step.output_key}={result.created_id}")
                else:
                    step.status = StepStatus.FAILED
                    plan.failed_steps += 1
                    logger.error(f"Step {step.id} failed: {result.error}")

        # Determine final status
        if plan.failed_steps == 0:
            plan.status = "completed"
        elif plan.completed_steps > 0:
            plan.status = "partial_failure"
        else:
            plan.status = "failed"

        logger.info(f"Plan {plan.id} finished: {plan.status} "
                    f"({plan.completed_steps}/{plan.estimated_steps} completed, "
                    f"{plan.failed_steps} failed)")

        return plan

    async def _execute_step(self, plan: Plan, step: Step) -> StepResult:
        """Execute a single step using appropriate sub-agent."""
        start_time = time.time()
        step.status = StepStatus.RUNNING

        # Resolve references in input data
        resolved_inputs = plan.resolve_references(step)

        # Find appropriate agent
        agent = self._find_agent(step)

        if not agent:
            return StepResult(
                step_id=step.id,
                success=False,
                error=f"No agent found for step type: {step.step_type}"
            )

        try:
            # Validate inputs
            validation_error = await agent.validate_inputs(step, resolved_inputs)
            if validation_error:
                return StepResult(
                    step_id=step.id,
                    success=False,
                    error=f"Validation failed: {validation_error}"
                )

            # Execute
            result = await agent.execute_step(step, resolved_inputs)
            result.duration_ms = int((time.time() - start_time) * 1000)

            # Call hooks
            if result.success:
                await agent.on_success(step, result)
            else:
                await agent.on_failure(step, result)

            return result

        except Exception as e:
            logger.exception(f"Step {step.id} raised exception")
            return StepResult(
                step_id=step.id,
                success=False,
                error=str(e),
                duration_ms=int((time.time() - start_time) * 1000)
            )

    def _find_agent(self, step: Step) -> Optional[BaseSubAgent]:
        """Find the appropriate agent for a step."""
        # Try by explicit agent_type first
        if step.agent_type and step.agent_type in self.sub_agents:
            return self.sub_agents[step.agent_type]

        # Try by step type support
        for agent in self.sub_agents.values():
            if agent.can_handle(step):
                return agent

        # Use fallback
        return self.fallback_agent
