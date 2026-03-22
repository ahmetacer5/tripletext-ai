"""
Voucher Agent - Handles vouchers and journal entries.
"""

import logging
from .base import BaseSubAgent
from .models import Step, StepResult, StepType

logger = logging.getLogger(__name__)


class VoucherAgent(BaseSubAgent):
    """Handles voucher creation for various scenarios."""

    agent_type = "voucher"
    supported_steps = [StepType.CREATE_VOUCHER.value]

    async def execute_step(self, step: Step, resolved_inputs: dict) -> StepResult:
        voucher_type = resolved_inputs.get("voucher_type", "generic")

        if voucher_type == "supplier_invoice_with_vat":
            return await self._create_supplier_invoice_voucher(step, resolved_inputs)
        elif voucher_type == "supplier_cost":
            return await self._create_supplier_cost_voucher(step, resolved_inputs)
        else:
            return await self._create_generic_voucher(step, resolved_inputs)

    async def _create_supplier_invoice_voucher(self, step: Step, inputs: dict) -> StepResult:
        """Create 3-posting voucher for supplier invoice with VAT (25%)."""
        supplier_id = inputs.get("supplier_id")
        gross = inputs.get("gross_amount", 0)
        description = inputs.get("description", "Supplier invoice")

        if not supplier_id:
            return StepResult(step.id, False, error="Missing supplier_id")
        if not gross:
            return StepResult(step.id, False, error="Missing gross_amount")

        # Calculate VAT (25%)
        net = gross / 1.25
        vat = gross - net

        # Get account IDs from cache
        expense_account = self.cache.account_7000 or self.cache.get_account_id(7000)
        vat_account = self.cache.account_2710 or self.cache.get_account_id(2710)
        supplier_account = self.cache.account_2400 or self.cache.get_account_id(2400)

        if not all([expense_account, vat_account, supplier_account]):
            return StepResult(step.id, False, error="Missing required account IDs")

        voucher = {
            "date": self.context.today,
            "description": description,
            "postings": [
                {
                    "account": {"id": expense_account},
                    "amountGross": round(net, 2),
                    "amountGrossCurrency": round(net, 2),
                    "row": 1
                },
                {
                    "account": {"id": vat_account},
                    "amountGross": round(vat, 2),
                    "amountGrossCurrency": round(vat, 2),
                    "row": 2
                },
                {
                    "account": {"id": supplier_account},
                    "amountGross": round(-gross, 2),
                    "amountGrossCurrency": round(-gross, 2),
                    "supplier": {"id": supplier_id},
                    "row": 3
                }
            ]
        }

        try:
            result = await self.client.create_voucher(voucher)
            voucher_id = result.get("value", {}).get("id")

            logger.info(f"Created supplier invoice voucher: {voucher_id} (gross={gross}, net={net}, vat={vat})")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=voucher_id,
                created_type="voucher",
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to create supplier invoice voucher: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _create_supplier_cost_voucher(self, step: Step, inputs: dict) -> StepResult:
        """Create simple 2-posting voucher for supplier cost (no VAT split)."""
        supplier_id = inputs.get("supplier_id")
        project_id = inputs.get("project_id")
        amount = inputs.get("amount", 0)
        description = inputs.get("description", "Supplier cost")

        if not supplier_id:
            return StepResult(step.id, False, error="Missing supplier_id")
        if not amount:
            return StepResult(step.id, False, error="Missing amount")

        # Get account IDs
        expense_account = self.cache.account_4300 or self.cache.get_account_id(4300)
        supplier_account = self.cache.account_2400 or self.cache.get_account_id(2400)

        if not all([expense_account, supplier_account]):
            return StepResult(step.id, False, error="Missing required account IDs")

        posting1 = {
            "account": {"id": expense_account},
            "amountGross": amount,
            "amountGrossCurrency": amount,
            "row": 1
        }
        if project_id:
            posting1["project"] = {"id": project_id}

        voucher = {
            "date": self.context.today,
            "description": f"Supplier cost - {description}",
            "postings": [
                posting1,
                {
                    "account": {"id": supplier_account},
                    "amountGross": -amount,
                    "amountGrossCurrency": -amount,
                    "supplier": {"id": supplier_id},
                    "row": 2
                }
            ]
        }

        try:
            result = await self.client.create_voucher(voucher)
            voucher_id = result.get("value", {}).get("id")

            logger.info(f"Created supplier cost voucher: {voucher_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=voucher_id,
                created_type="voucher",
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to create supplier cost voucher: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _create_generic_voucher(self, step: Step, inputs: dict) -> StepResult:
        """Create generic voucher from postings data."""
        postings = inputs.get("postings", [])
        description = inputs.get("description", "Voucher")

        if not postings:
            return StepResult(step.id, False, error="No postings provided")

        voucher = {
            "date": self.context.today,
            "description": description,
            "postings": postings
        }

        try:
            result = await self.client.create_voucher(voucher)
            voucher_id = result.get("value", {}).get("id")

            logger.info(f"Created voucher: {voucher_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=voucher_id,
                created_type="voucher",
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to create voucher: {e}")
            return StepResult(step.id, False, error=str(e))
