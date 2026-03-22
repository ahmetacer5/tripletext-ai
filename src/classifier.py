"""
Task Classification - Determine task type before execution.
Uses simple keyword matching + LLM for ambiguous cases.
"""

import re
from typing import Optional
from dataclasses import dataclass

@dataclass
class TaskClassification:
    task_type: str
    confidence: float
    subtypes: list[str]
    has_files: bool
    language: str

# Task type patterns with keywords in multiple languages
TASK_PATTERNS = {
    "employee_create": {
        "keywords": [
            "opprett ansatt", "create employee", "créer employé", "crear empleado",
            "mitarbeiter erstellen", "criar funcionário", "ny ansatt", "new employee",
            "legg til ansatt", "add employee", "ansett", "hire"
        ],
        "negative": ["delete", "slett", "fjern", "remove"]
    },
    "customer_invoice": {
        "keywords": [
            "faktura", "invoice", "rechnung", "factura", "facture", "fatura",
            "opprett faktura", "create invoice", "send faktura"
        ],
        "requires": ["customer", "kunde", "client", "klient"]
    },
    "project_lifecycle": {
        "keywords": [
            "project lifecycle", "prosjektlivssyklus", "cycle de vie", "ciclo de vida",
            "complete project", "fullstendig prosjekt", "budget", "log time", "logg tid",
            "register time", "supplier cost", "coût fournisseur", "leverandørkostnad"
        ],
        "subtypes": ["has_budget", "has_timesheet", "has_supplier_cost", "has_invoice"]
    },
    "supplier_invoice": {
        "keywords": [
            "leverandørfaktura", "supplier invoice", "incoming invoice", "inngående faktura",
            "facture fournisseur", "lieferantenrechnung", "factura proveedor"
        ],
        "subtypes": ["with_vat", "without_vat"]
    },
    "travel_expense": {
        "keywords": [
            "reiseregning", "travel expense", "reisekostnader", "frais de déplacement",
            "gastos de viaje", "reisekosten", "despesas de viagem", "utlegg",
            "mileage", "kjøregodtgjørelse", "per diem", "diett", "dietpenger"
        ]
    },
    "credit_note": {
        "keywords": [
            "kreditnota", "credit note", "kreditering", "gutschrift", "nota de crédito",
            "avoir", "storno", "reverse invoice"
        ]
    },
    "payment_registration": {
        "keywords": [
            "registrer betaling", "register payment", "motta betaling", "receive payment",
            "innbetaling", "payment received", "betalt", "paid"
        ]
    },
    "department_create": {
        "keywords": [
            "opprett avdeling", "create department", "ny avdeling", "new department",
            "abteilung erstellen", "créer département", "crear departamento"
        ]
    },
    "ledger_analysis": {
        "keywords": [
            "analyser", "analyze", "analysieren", "analizar", "finn", "find",
            "kostnadskonto", "cost account", "største", "largest", "høyeste", "highest",
            "sammenlign", "compare", "økning", "increase", "auke"
        ]
    },
    "voucher_create": {
        "keywords": [
            "bilag", "voucher", "bokfør", "journal entry", "postering", "posting"
        ]
    },
    "product_create": {
        "keywords": [
            "opprett produkt", "create product", "nytt produkt", "new product",
            "legg til produkt", "add product"
        ]
    },
    "customer_create": {
        "keywords": [
            "opprett kunde", "create customer", "ny kunde", "new customer",
            "legg til kunde", "add customer", "créer client", "crear cliente"
        ]
    },
    "bank_reconciliation": {
        "keywords": [
            "bankavstemming", "bank reconciliation", "avstemming", "reconcile",
            "bankutskrift", "bank statement", "kontoauszug", "relevé bancaire"
        ]
    }
}

# Language detection patterns
LANGUAGE_PATTERNS = {
    "nb": ["opprett", "ansatt", "faktura", "avdeling", "kunde", "prosjekt", "bilag"],
    "nn": ["opprett", "auke", "konto", "prosjekt", "aktivitet"],
    "en": ["create", "employee", "invoice", "department", "customer", "project"],
    "de": ["erstellen", "mitarbeiter", "rechnung", "abteilung", "kunde", "projekt"],
    "fr": ["créer", "employé", "facture", "département", "client", "projet"],
    "es": ["crear", "empleado", "factura", "departamento", "cliente", "proyecto"],
    "pt": ["criar", "funcionário", "fatura", "departamento", "cliente", "projeto"]
}


def detect_language(prompt: str) -> str:
    """Detect prompt language."""
    prompt_lower = prompt.lower()
    scores = {}

    for lang, keywords in LANGUAGE_PATTERNS.items():
        scores[lang] = sum(1 for kw in keywords if kw in prompt_lower)

    if not any(scores.values()):
        return "en"

    return max(scores, key=scores.get)


def classify_task(prompt: str, has_files: bool = False) -> TaskClassification:
    """Classify task type from prompt."""
    prompt_lower = prompt.lower()

    # Detect language
    language = detect_language(prompt)

    # Score each task type
    scores = {}
    subtypes_found = {}

    for task_type, config in TASK_PATTERNS.items():
        score = 0
        subtypes = []

        # Check keywords
        for keyword in config.get("keywords", []):
            if keyword in prompt_lower:
                score += 1

        # Check negative keywords (reduce score)
        for neg in config.get("negative", []):
            if neg in prompt_lower:
                score -= 2

        # Check required keywords
        if "requires" in config:
            has_required = any(req in prompt_lower for req in config["requires"])
            if not has_required:
                score = 0

        # Detect subtypes
        if "subtypes" in config:
            for subtype in config["subtypes"]:
                subtype_keywords = {
                    "has_budget": ["budget", "budsjett"],
                    "has_timesheet": ["time", "tid", "hours", "timer", "log time", "logg tid"],
                    "has_supplier_cost": ["supplier cost", "leverandørkost", "coût fournisseur"],
                    "has_invoice": ["invoice", "faktura", "facture"],
                    "with_vat": ["mva", "vat", "iva", "tva"],
                    "without_vat": []
                }
                if any(kw in prompt_lower for kw in subtype_keywords.get(subtype, [])):
                    subtypes.append(subtype)

        scores[task_type] = score
        subtypes_found[task_type] = subtypes

    # File-based task detection
    if has_files:
        if any(kw in prompt_lower for kw in ["csv", "bankutskrift", "bank statement"]):
            scores["bank_reconciliation"] = scores.get("bank_reconciliation", 0) + 3
        if any(kw in prompt_lower for kw in ["pdf", "kvittering", "receipt"]):
            scores["travel_expense"] = scores.get("travel_expense", 0) + 2

    # Get best match
    if not any(scores.values()):
        task_type = "generic"
        confidence = 0.0
        subtypes = []
    else:
        task_type = max(scores, key=scores.get)
        max_score = scores[task_type]
        confidence = min(1.0, max_score / 3.0)  # Normalize to 0-1
        subtypes = subtypes_found.get(task_type, [])

    return TaskClassification(
        task_type=task_type,
        confidence=confidence,
        subtypes=subtypes,
        has_files=has_files,
        language=language
    )
