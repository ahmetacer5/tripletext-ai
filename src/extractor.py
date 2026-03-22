"""
Data Extractor - Extract structured data from natural language prompts.
Uses LLM for intelligent extraction.
"""

import json
import logging
import re
from typing import Any, Optional
from dataclasses import dataclass

import anthropic

logger = logging.getLogger(__name__)


@dataclass
class ExtractedData:
    """Structured data extracted from prompt."""
    raw_prompt: str
    task_type: str

    # Common fields
    entities: dict[str, Any]  # customers, suppliers, employees, etc.
    amounts: dict[str, float]  # budget, cost, price, etc.
    dates: dict[str, str]  # start_date, end_date, invoice_date, etc.

    # Task-specific
    project: Optional[dict] = None
    invoice: Optional[dict] = None
    voucher: Optional[dict] = None
    timesheet_entries: Optional[list] = None


EXTRACTION_PROMPT = """Extract structured data from this accounting task. Return valid JSON only.

Task: {prompt}

Extract into this structure:
{{
  "entities": {{
    "customer": {{"name": "...", "org_no": "..."}},
    "supplier": {{"name": "...", "org_no": "..."}},
    "employees": [{{"name": "...", "email": "...", "role": "...", "hours": 0}}],
    "project": {{"name": "...", "budget": 0}},
    "product": {{"name": "...", "price": 0, "quantity": 1}}
  }},
  "amounts": {{
    "budget": 0,
    "supplier_cost": 0,
    "invoice_amount": 0,
    "price": 0
  }},
  "dates": {{
    "start_date": "YYYY-MM-DD",
    "invoice_date": "YYYY-MM-DD"
  }}
}}

Rules:
- Use null for missing values
- org_no should be digits only (remove spaces/dashes)
- Amounts in NOK as numbers
- Dates as YYYY-MM-DD (use today if not specified: 2026-03-21)
- Extract ALL mentioned entities
- hours should be numeric

Return ONLY valid JSON, no explanation."""


def extract_with_regex(prompt: str) -> dict:
    """Extract common patterns with regex as fallback."""
    data = {
        "entities": {},
        "amounts": {},
        "dates": {}
    }

    # Organization numbers (Norwegian format: 9 digits)
    org_nos = re.findall(r'\b(\d{9})\b', prompt.replace(" ", ""))
    if org_nos:
        data["org_numbers"] = org_nos

    # Amounts in NOK
    amounts = re.findall(r'(\d+(?:\s?\d+)*)\s*(?:NOK|kr|kroner)', prompt, re.IGNORECASE)
    if amounts:
        data["amounts"]["found"] = [int(a.replace(" ", "")) for a in amounts]

    # Hours
    hours = re.findall(r'(\d+)\s*(?:hours|timer|heures|horas|stunden|ore)', prompt, re.IGNORECASE)
    if hours:
        data["hours"] = [int(h) for h in hours]

    # Emails
    emails = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', prompt)
    if emails:
        data["emails"] = emails

    # Dates (various formats)
    dates = re.findall(r'\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4}|\d{2}\.\d{2}\.\d{4}', prompt)
    if dates:
        data["dates"]["found"] = dates

    return data


async def extract_data(
    prompt: str,
    task_type: str,
    anthropic_client: anthropic.Anthropic,
    model: str = "claude-sonnet-4-20250514"
) -> ExtractedData:
    """Extract structured data from prompt using LLM."""

    # First try regex extraction
    regex_data = extract_with_regex(prompt)

    # Then use LLM for intelligent extraction
    try:
        response = anthropic_client.messages.create(
            model=model,
            messages=[
                {"role": "user", "content": EXTRACTION_PROMPT.format(prompt=prompt)}
            ],
            max_tokens=1000,
        )

        content = response.content[0].text.strip()

        # Clean up response (remove markdown code blocks if present)
        if content.startswith("```"):
            content = re.sub(r'^```(?:json)?\n?', '', content)
            content = re.sub(r'\n?```$', '', content)

        # Try to fix common JSON issues
        # Remove trailing commas before } or ]
        content = re.sub(r',\s*([}\]])', r'\1', content)
        # Fix unquoted null values
        content = re.sub(r':\s*null\s*([,}\]])', r': null\1', content)

        llm_data = json.loads(content)

    except Exception as e:
        logger.warning(f"LLM extraction failed: {e}, using regex fallback")
        llm_data = {
            "entities": {},
            "amounts": regex_data.get("amounts", {}),
            "dates": regex_data.get("dates", {})
        }

    # Merge regex and LLM data
    entities = llm_data.get("entities", {})
    amounts = llm_data.get("amounts", {})
    dates = llm_data.get("dates", {})

    # Add regex-found emails to employees if not already present
    if regex_data.get("emails"):
        employees = entities.get("employees", [])
        existing_emails = {e.get("email") for e in employees if e}
        for email in regex_data["emails"]:
            if email not in existing_emails:
                employees.append({"email": email})
        entities["employees"] = employees

    # Build task-specific structures
    project = None
    if entities.get("project"):
        project = {
            "name": entities["project"].get("name"),
            "budget": amounts.get("budget") or entities["project"].get("budget"),
            "customer": entities.get("customer")
        }

    timesheet_entries = None
    if entities.get("employees"):
        timesheet_entries = []
        for emp in entities["employees"]:
            if emp and emp.get("hours"):
                timesheet_entries.append({
                    "email": emp.get("email"),
                    "name": emp.get("name"),
                    "hours": emp.get("hours")
                })

    return ExtractedData(
        raw_prompt=prompt,
        task_type=task_type,
        entities=entities,
        amounts=amounts,
        dates=dates,
        project=project,
        timesheet_entries=timesheet_entries
    )
