"""
Invoice Agent - Handles orders, invoices, and payments.
"""

import logging
from .base import BaseSubAgent
from .models import Step, StepResult, StepType

logger = logging.getLogger(__name__)


class InvoiceAgent(BaseSubAgent):
    """Handles order and invoice operations."""

    agent_type = "invoice"
    supported_steps = [
        StepType.CREATE_ORDER.value,
        StepType.INVOICE_ORDER.value,
        StepType.REGISTER_PAYMENT.value,
        StepType.CREATE_CREDIT_NOTE.value
    ]

    async def execute_step(self, step: Step, resolved_inputs: dict) -> StepResult:
        if step.step_type == StepType.CREATE_ORDER:
            return await self._create_order(step, resolved_inputs)
        elif step.step_type == StepType.INVOICE_ORDER:
            return await self._invoice_order(step, resolved_inputs)
        elif step.step_type == StepType.REGISTER_PAYMENT:
            return await self._register_payment(step, resolved_inputs)
        elif step.step_type == StepType.CREATE_CREDIT_NOTE:
            return await self._create_credit_note(step, resolved_inputs)

        return StepResult(step.id, False, error="Unsupported step type")

    async def _create_order(self, step: Step, inputs: dict) -> StepResult:
        """Create order with order lines."""
        customer_id = inputs.get("customer_id")
        product_id = inputs.get("product_id")
        project_id = inputs.get("project_id")
        quantity = inputs.get("quantity", 1)

        if not customer_id:
            return StepResult(step.id, False, error="Missing customer_id")
        if not product_id:
            return StepResult(step.id, False, error="Missing product_id")

        try:
            order_data = {
                "customer": {"id": customer_id},
                "orderDate": self.context.today,
                "deliveryDate": self.context.today,
                "orderLines": [{
                    "product": {"id": product_id},
                    "count": quantity
                }]
            }

            if project_id:
                order_data["project"] = {"id": project_id}

            result = await self.client.create_order(order_data)
            order_id = result.get("value", {}).get("id")

            logger.info(f"Created order: {order_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=order_id,
                created_type="order",
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to create order: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _invoice_order(self, step: Step, inputs: dict) -> StepResult:
        """Convert order to invoice."""
        order_id = inputs.get("order_id")

        if not order_id:
            return StepResult(step.id, False, error="Missing order_id")

        try:
            result = await self.client.invoice_order(order_id, self.context.today)

            # Extract invoice ID from response
            invoice_id = result.get("value", {}).get("id")

            logger.info(f"Invoiced order {order_id} -> invoice {invoice_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=invoice_id,
                created_type="invoice",
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to invoice order: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _register_payment(self, step: Step, inputs: dict) -> StepResult:
        """Register payment on invoice."""
        invoice_id = inputs.get("invoice_id")
        amount = inputs.get("amount")
        payment_date = inputs.get("payment_date", self.context.today)

        if not invoice_id:
            return StepResult(step.id, False, error="Missing invoice_id")

        try:
            # Get payment type
            payment_type_id = self.cache.incoming_payment_type_id
            if not payment_type_id:
                payment_types = await self.client.list_payment_types()
                for pt in payment_types.get("values", []):
                    if pt.get("isIncomingPayment"):
                        payment_type_id = pt["id"]
                        break

            # If no amount, get from invoice
            if not amount:
                invoice = await self.client.get_invoice(invoice_id)
                amount = invoice.get("value", {}).get("balance") or invoice.get("value", {}).get("amount")

            result = await self.client.register_invoice_payment(
                invoice_id, payment_date, amount, payment_type_id
            )

            logger.info(f"Registered payment {amount} on invoice {invoice_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to register payment: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _create_credit_note(self, step: Step, inputs: dict) -> StepResult:
        """Create credit note for invoice."""
        invoice_id = inputs.get("invoice_id")
        comment = inputs.get("comment", "")

        if not invoice_id:
            return StepResult(step.id, False, error="Missing invoice_id")

        try:
            result = await self.client.create_credit_note(
                invoice_id, self.context.today, comment
            )

            logger.info(f"Created credit note for invoice {invoice_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to create credit note: {e}")
            return StepResult(step.id, False, error=str(e))
