"""
Employee Agent - Handles employees and employment.
"""

import logging
from .base import BaseSubAgent
from .models import Step, StepResult, StepType

logger = logging.getLogger(__name__)


class EmployeeAgent(BaseSubAgent):
    """Handles employee creation and management."""

    agent_type = "employee"
    supported_steps = [StepType.CREATE_EMPLOYEE.value]

    async def execute_step(self, step: Step, resolved_inputs: dict) -> StepResult:
        if step.step_type == StepType.CREATE_EMPLOYEE:
            return await self._create_employee(step, resolved_inputs)

        return StepResult(step.id, False, error="Unsupported step type")

    async def _create_employee(self, step: Step, inputs: dict) -> StepResult:
        """Create employee with employment record."""
        name = inputs.get("name", "")
        email = inputs.get("email", "")
        role = inputs.get("role", "")

        # Parse name
        parts = name.split() if name else []
        first_name = parts[0] if parts else "First"
        last_name = " ".join(parts[1:]) if len(parts) > 1 else "Last"

        # Generate email if not provided
        if not email:
            email = f"{first_name.lower()}.{last_name.lower()}@example.com"

        # Determine user type
        user_type = "EXTENDED" if role and role.lower() in ["admin", "administrator"] else "NO_ACCESS"

        try:
            # Create employee
            employee_data = {
                "firstName": first_name,
                "lastName": last_name,
                "email": email,
                "dateOfBirth": "1990-01-01",
                "userType": user_type
            }

            result = await self.client.create_employee(employee_data)
            employee_id = result.get("value", {}).get("id")

            if not employee_id:
                return StepResult(step.id, False, error="No employee ID returned")

            # Create employment
            employment_data = {
                "employee": {"id": employee_id},
                "startDate": self.context.today
            }
            await self.client.create_employment(employment_data)

            logger.info(f"Created employee {employee_id}: {first_name} {last_name} ({email})")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=employee_id,
                created_type="employee"
            )
        except Exception as e:
            logger.error(f"Failed to create employee: {e}")
            return StepResult(step.id, False, error=str(e))
