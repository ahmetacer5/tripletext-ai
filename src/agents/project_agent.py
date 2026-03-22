"""
Project Agent - Handles projects, activities, and timesheets.
"""

import logging
from .base import BaseSubAgent
from .models import Step, StepResult, StepType

logger = logging.getLogger(__name__)


class ProjectAgent(BaseSubAgent):
    """Handles project, activity, and timesheet operations."""

    agent_type = "project"
    supported_steps = [
        StepType.CREATE_PROJECT.value,
        StepType.CREATE_ACTIVITY.value,
        StepType.LOG_TIMESHEET.value
    ]

    async def execute_step(self, step: Step, resolved_inputs: dict) -> StepResult:
        if step.step_type == StepType.CREATE_PROJECT:
            return await self._create_project(step, resolved_inputs)
        elif step.step_type == StepType.CREATE_ACTIVITY:
            return await self._create_activity(step, resolved_inputs)
        elif step.step_type == StepType.LOG_TIMESHEET:
            return await self._log_timesheet(step, resolved_inputs)

        return StepResult(step.id, False, error="Unsupported step type")

    async def _create_project(self, step: Step, inputs: dict) -> StepResult:
        """Create a project."""
        name = inputs.get("name", "Project")
        customer_id = inputs.get("customer_id")
        is_internal = inputs.get("is_internal", not bool(customer_id))

        try:
            project_data = {
                "name": name,
                "startDate": self.context.today,
                "projectManager": {"id": self.cache.employee_id},
                "isInternal": is_internal
            }

            if customer_id:
                project_data["customer"] = {"id": customer_id}

            result = await self.client.create_project(project_data)
            project_id = result.get("value", {}).get("id")

            logger.info(f"Created project: {name} (id={project_id})")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=project_id,
                created_type="project",
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to create project: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _create_activity(self, step: Step, inputs: dict) -> StepResult:
        """Create activity for a project."""
        project_id = inputs.get("project_id")
        name = inputs.get("name", "Project Work")

        if not project_id:
            return StepResult(step.id, False, error="Missing project_id")

        # Check if activity already exists for this project
        if project_id in self.cache.activities:
            activity_id = self.cache.activities[project_id]
            logger.info(f"Using cached activity {activity_id} for project {project_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=activity_id,
                created_type="activity"
            )

        try:
            # Try to find existing activity
            result = await self.client.list_activities(projectId=project_id)
            values = result.get("values", [])

            if values:
                activity_id = values[0]["id"]
                self.cache.activities[project_id] = activity_id
                logger.info(f"Found existing activity {activity_id} for project {project_id}")
                return StepResult(
                    step_id=step.id,
                    success=True,
                    created_id=activity_id,
                    created_type="activity"
                )

            # Create new activity - standalone, linked to projects via timesheet entries
            activity_data = {
                "name": name,
                "activityType": 2  # PROJECT_HOURLY_RATE - allows timesheet entries
            }
            result = await self.client.create_activity(activity_data)
            activity_id = result.get("value", {}).get("id")

            if activity_id:
                self.cache.activities[project_id] = activity_id

            logger.info(f"Created activity {activity_id} for project {project_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                created_id=activity_id,
                created_type="activity",
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to create activity: {e}")
            return StepResult(step.id, False, error=str(e))

    async def _log_timesheet(self, step: Step, inputs: dict) -> StepResult:
        """Log timesheet entry."""
        project_id = inputs.get("project_id")
        activity_id = inputs.get("activity_id")
        email = inputs.get("email")
        hours = inputs.get("hours")

        if not project_id:
            return StepResult(step.id, False, error="Missing project_id")
        if not activity_id:
            return StepResult(step.id, False, error="Missing activity_id")
        if not hours:
            return StepResult(step.id, False, error="Missing hours")

        try:
            # Find employee by email
            employee_id = None
            if email:
                employee_id = await self.cache.get_employee_by_email(self.client, email)

            # Fall back to current employee
            if not employee_id:
                employee_id = self.cache.employee_id

            if not employee_id:
                return StepResult(step.id, False, error="Could not determine employee")

            timesheet_data = {
                "employee": {"id": employee_id},
                "project": {"id": project_id},
                "activity": {"id": activity_id},
                "date": self.context.today,
                "hours": hours
            }

            result = await self.client.create_timesheet_entry(timesheet_data)

            logger.info(f"Logged {hours}h for employee {employee_id} on project {project_id}")
            return StepResult(
                step_id=step.id,
                success=True,
                response=result
            )
        except Exception as e:
            logger.error(f"Failed to log timesheet: {e}")
            return StepResult(step.id, False, error=str(e))
