"""
Entity Agent - Handles customers, suppliers, and products.
"""

import logging
from .base import BaseSubAgent
from .models import Step, StepResult, StepType

logger = logging.getLogger(__name__)


class EntityAgent(BaseSubAgent):
    """Handles entity creation: customers, suppliers, products."""

    agent_type = "entity"
    supported_steps = [
        StepType.CREATE_CUSTOMER.value,
        StepType.CREATE_SUPPLIER.value,
        StepType.CREATE_PRODUCT.value
    ]

    async def execute_step(self, step: Step, resolved_inputs: dict) -> StepResult:
        if step.step_type == StepType.CREATE_CUSTOMER:
            return await self._create_customer(step, resolved_inputs)
        elif step.step_type == StepType.CREATE_SUPPLIER:
            return await self._create_supplier(step, resolved_inputs)
        elif step.step_type == StepType.CREATE_PRODUCT:
            return await self._create_product(step, resolved_inputs)

        return StepResult(step.id, False, error="Unsupported step type")

    async def _create_customer(self, step: Step, inputs: dict) -> StepResult:
        """Create or find customer."""
        name = inputs.get("name") or "Customer"
        org_no = inputs.get("org_no")

        # Fail if no meaningful customer identifier
        if name == "Customer" and not org_no:
            return StepResult(step.id, False, error="No customer name or org number provided")

        try:
            customer_id = await self.cache.get_or_create_customer(
                self.client, name, org_no
            )
            logger.info(f"Customer ready: {name} (id={customer_id})")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=customer_id,
                created_type="customer"
            )
        except Exception as e:
            logger.error(f"Failed to create customer: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _create_supplier(self, step: Step, inputs: dict) -> StepResult:
        """Create or find supplier."""
        name = inputs.get("name", "Supplier")
        org_no = inputs.get("org_no")

        try:
            supplier_id = await self.cache.get_or_create_supplier(
                self.client, name, org_no
            )
            logger.info(f"Supplier ready: {name} (id={supplier_id})")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=supplier_id,
                created_type="supplier"
            )
        except Exception as e:
            logger.error(f"Failed to create supplier: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _create_product(self, step: Step, inputs: dict) -> StepResult:
        """Create or find product."""
        name = inputs.get("name", "Product")
        price = inputs.get("price", 0)

        try:
            product_id = await self.cache.get_or_create_product(
                self.client, name, price
            )
            logger.info(f"Product ready: {name} (id={product_id})")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=product_id,
                created_type="product"
            )
        except Exception as e:
            logger.error(f"Failed to create product: {e}")
            return StepResult(step.id, False, error=str(e))
