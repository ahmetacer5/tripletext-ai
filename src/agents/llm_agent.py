"""
LLM Fallback Agent - Uses LLM-driven execution for complex/unknown tasks.
"""

import logging
from .base import BaseSubAgent
from .models import Step, StepResult, StepType

logger = logging.getLogger(__name__)


class LLMFallbackAgent(BaseSubAgent):
    """Fallback agent that uses LLM-driven execution via v2 agent."""

    agent_type = "llm_fallback"
    supported_steps = [
        StepType.LLM_DRIVEN.value,
        StepType.GENERIC_API.value
    ]

    async def execute_step(self, step: Step, resolved_inputs: dict) -> StepResult:
        prompt = resolved_inputs.get("prompt", "")

        if not prompt:
            return StepResult(step.id, False, error="No prompt provided for LLM execution")

        try:
            # Import v2 agent for fallback
            from ..agent_v2 import AccountingAgentV2

            v2_agent = AccountingAgentV2(self.client)
            v2_agent.files = self.context.files
            v2_agent._context_cache = {
                "employee_id": self.cache.employee_id,
                "company_id": self.cache.company_id
            }

            logger.info(f"Delegating to LLM agent: {prompt[:100]}...")
            await v2_agent.execute_task(prompt, self.context.files)

            logger.info("LLM agent completed successfully")
            return StepResult(
                step_id=step.id,
                success=True
            )
        except Exception as e:
            logger.error(f"LLM agent failed: {e}")
            return StepResult(step.id, False, error=str(e))
