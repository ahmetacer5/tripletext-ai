"""
Optimized Accounting Agent v2
- Minimal initial context (~2k tokens vs ~11k)
- Dynamic tool loading based on task analysis
- Sub-agent orchestration for complex tasks
"""

import io
import json
import logging
import os
from typing import Any, Optional

import anthropic
from .tripletex_client import TripletexClient

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# =============================================================================
# TOOL REGISTRY - All tools organized by category
# =============================================================================

TOOL_CATEGORIES = {
    "context": {
        "description": "Get company context, employee info, departments",
        "keywords": ["context", "company", "whoami", "department", "start"],
        "tools": ["get_context"]
    },
    "employee": {
        "description": "Employee management, employment records, HR tasks, onboarding",
        "keywords": ["employee", "employment", "ansatt", "mitarbeiter", "empleado", "empregado", "employé", "staff", "hire", "admin", "administrator", "funcionário", "arbeitnehmer", "salarié", "kontoadministrator", "ansatte", "personal", "arbejdstager", "medarbejder", "onboarding", "tilsett", "tilsatt", "arslonn", "årslønn", "årslön", "verwalter", "administrateur", "administrador", "gerente", "kontoansvarlig", "systemadministrator", "systemverwalter"],
        "tools": ["list_employees", "create_employee", "create_employment", "list_employments", "update_employee", "create_employment_details"]
    },
    "customer": {
        "description": "Customer/client management",
        "keywords": ["customer", "client", "kunde", "klient", "cliente", "buyer", "kunden", "opprett kunden", "kundin", "käufer", "acheteur", "comprador", "acquirente"],
        "tools": ["list_customers", "create_customer", "update_customer"]
    },
    "supplier": {
        "description": "Supplier/vendor management",
        "keywords": ["supplier", "vendor", "leverandør", "lieferant", "proveedor", "fournisseur", "fornecedor"],
        "tools": ["list_suppliers", "create_supplier", "update_supplier"]
    },
    "product": {
        "description": "Product catalog management",
        "keywords": ["product", "produkt", "producto", "produto", "produit", "item", "article", "vare", "artikkel"],
        "tools": ["list_products", "create_product", "update_product", "list_vat_types"]
    },
    "order_invoice": {
        "description": "Orders, invoices, payments, credit notes, payment reversals, currency exchange",
        "keywords": ["order", "invoice", "faktura", "rechnung", "factura", "facture", "payment", "betaling", "credit", "kreditnota", "send", "envoy", "envie", "hors tva", "excl", "nok", "stornieren", "reverse", "cancel", "zurückgebucht", "annuler", "sin iva", "ohne mwst", "sans tva", "sem iva", "agio", "valuta", "kurs", "eur", "usd", "currency", "exchange", "ordre", "bestilling", "auftrag", "pedido", "encomenda", "commande", "nota de crédito", "gutschrift", "avoir", "fatura", "nota fiscal", "fattura"],
        "tools": ["list_orders", "create_order", "invoice_order", "list_invoices", "get_invoice", "send_invoice",
                  "register_payment", "create_credit_note", "list_payment_types", "list_products", "create_product",
                  "list_postings", "reverse_voucher", "list_vat_types", "list_customers", "create_customer", "list_accounts", "create_voucher"]
    },
    "project": {
        "description": "Project management, timesheet, hourly rates",
        "keywords": ["project", "prosjekt", "projekt", "proyecto", "projeto", "timesheet", "hours", "timer", "hourly", "activity", "hora", "horas", "stunden", "aktivitet"],
        "tools": ["list_projects", "create_project", "update_project", "create_timesheet_entry", "list_activities", "create_activity"]
    },
    "department": {
        "description": "Department/division management",
        "keywords": ["department", "avdeling", "abteilung", "departamento", "département", "division", "sektor"],
        "tools": ["list_departments", "create_department", "update_department"]
    },
    "voucher": {
        "description": "Vouchers, journal entries, ledger postings, corrections, analysis",
        "keywords": ["voucher", "bilag", "journal", "posting", "ledger", "konto", "account", "bokfør",
                     "correction", "korreksjon", "korrigering", "feil", "error", "wrong", "manglende", "missing", "falta", "faltar",
                     "duplicate", "duplikat", "duplicado", "reverse", "rett", "fix", "corrigir", "corrija", "erros",
                     "analyze", "analys", "increase", "decrease", "compare", "aumento", "aumentaram", "maior",
                     "biggest", "largest", "top", "iva", "mva", "vat", "livro razão", "razón", "hauptbuch",
                     "buchung", "asiento", "écriture", "lançamento", "kontering", "beleg", "registrazione"],
        "tools": ["create_voucher", "list_accounts", "list_vat_types", "list_postings", "reverse_voucher", "analyze_expense_changes"]
    },
    "supplier_invoice": {
        "description": "Incoming/supplier invoices with VAT",
        "keywords": ["leverandørfaktura", "incoming invoice", "supplier invoice", "inngående", "mva", "vat input",
                     "factura del proveedor", "iva soportado", "lieferantenrechnung",
                     "facture fournisseur", "fatura do fornecedor", "hemos recibido", "eingangsrechnung"],
        "tools": ["list_suppliers", "create_supplier", "create_voucher", "list_accounts", "list_vat_types"]
    },
    "travel": {
        "description": "Travel expenses, mileage, per diem",
        "keywords": ["travel", "reise", "expense", "mileage", "km", "diem", "allowance", "utlegg", "tagegeld", "diäten", "reisekost",
                     "viagem", "despesa de viagem", "ajudas de custo", "voyage", "frais de déplacement", "indemnité",
                     "viaje", "gastos de viaje", "dietas", "reisekostnader", "reiseregning", "dagpenger", "tagesgeld",
                     "kilometergodtgjørelse", "kjøregodtgjørelse", "spese di viaggio", "diaria", "perdiem"],
        "tools": ["list_employees", "create_travel_expense", "create_travel_cost", "create_mileage_allowance",
                  "create_per_diem", "list_cost_categories", "list_travel_payment_types", "deliver_travel_expense"]
    },
    "salary": {
        "description": "Payroll, salary processing",
        "keywords": ["salary", "lønn", "gehalt", "salario", "salário", "salaire", "payroll", "bonus", "wage", "lön", "grunnlønn", "bónus"],
        "tools": ["list_salary_types", "create_salary_transaction", "list_employees", "list_employments", "create_employment",
                  "create_voucher", "list_accounts", "list_vat_types"]
    },
    "dimension": {
        "description": "Custom accounting dimensions",
        "keywords": ["dimension", "dimensjon", "custom", "free", "produktlinje", "prosjekttype",
                     "dimensão", "contabilística", "comptable", "buchhaltungsdimension", "dimensión contable"],
        "tools": ["create_accounting_dimension", "create_accounting_dimension_value", "list_accounting_dimensions",
                  "list_accounting_dimension_values", "create_voucher", "list_accounts"]
    },
    "file": {
        "description": "File processing - PDF, CSV, text files",
        "keywords": ["pdf", "file", "attachment", "document", "extract"],
        "tools": ["extract_file_text"]
    },
    "bank_reconciliation": {
        "description": "Bank reconciliation from CSV/statement",
        "keywords": ["bankutskrift", "bank statement", "reconciliation", "avstemming", "abgleich", "rapprochement", "conciliación", "reconciliação", "kontoauszug", "relevé bancaire", "extracto bancario", "extrato bancário", "bankavstemming"],
        "tools": ["extract_file_text", "list_postings", "list_accounts", "create_voucher", "list_customers", "list_suppliers", "list_invoices", "register_payment", "list_payment_types"]
    },
    "year_end": {
        "description": "Year-end closing, depreciation, tax provision, prepaid expenses",
        "keywords": ["year-end", "year end", "årsavslutning", "årsoppgjør", "clôture", "jahresabschluss", "cierre anual", "encerramento",
                     "depreciation", "avskrivning", "amortissement", "abschreibung", "depreciación", "amortização",
                     "tax provision", "skatteavsetning", "provision d'impôt", "steuerrückstellung", "provisión de impuesto",
                     "prepaid", "forskuddsbetalt", "charges constatées d'avance", "prepago", "pré-pago",
                     "immobilisations", "fixed asset", "anleggsmidler", "anleihe", "aktiva", "ativo fixo",
                     "linéaire", "linear", "lineær", "straight-line"],
        "tools": ["list_accounts", "create_voucher", "list_postings", "list_vat_types"]
    }
}

# =============================================================================
# COMPACT TOOL DEFINITIONS - Full schemas loaded on demand
# =============================================================================

TOOL_SCHEMAS = {
    "get_context": {
        "name": "get_context",
        "description": "Get employeeId, companyId, departments, VAT types. Call FIRST! Returns vat25TypeId (OUTPUT VAT for SALES), vat25InputTypeId (INPUT VAT for EXPENSES), vat0TypeId (0% VAT).",
        "parameters": {"type": "object", "properties": {}}
    },
    "extract_file_text": {
        "name": "extract_file_text",
        "description": "LOCAL TOOL - Extract text from attached file. ALWAYS call this FIRST when files are attached! Returns account numbers, amounts, dates, names from invoices/receipts. Works for PDF, CSV, text files.",
        "parameters": {
            "type": "object",
            "properties": {"filename": {"type": "string", "description": "Exact filename from attached files list"}},
            "required": ["filename"]
        }
    },
    "list_employees": {
        "name": "list_employees",
        "description": "List/search employees",
        "parameters": {
            "type": "object",
            "properties": {
                "firstName": {"type": "string"},
                "lastName": {"type": "string"},
                "email": {"type": "string"}
            }
        }
    },
    "create_employee": {
        "name": "create_employee",
        "description": "Create employee. EXTRACT EXACT VALUES from prompt! firstName/lastName MUST be the exact names from the task. userType='EXTENDED' if admin/administrator/kontoadministrator/Verwalter/administrateur/administrador/gerente mentioned.",
        "parameters": {
            "type": "object",
            "properties": {
                "firstName": {"type": "string", "description": "EXACT first name from the prompt"},
                "lastName": {"type": "string", "description": "EXACT last name from the prompt"},
                "email": {"type": "string", "description": "EXACT email from the prompt (if mentioned)"},
                "dateOfBirth": {"type": "string", "description": "YYYY-MM-DD, use 1990-01-01 if not specified"},
                "userType": {"type": "string", "description": "EXTENDED if admin/administrator/kontoadministrator/Verwalter/administrateur/administrador mentioned, else NO_ACCESS"},
                "department": {"type": "object", "description": "{id: dept_id}"}
            },
            "required": ["firstName", "lastName"]
        }
    },
    "create_employment": {
        "name": "create_employment",
        "description": "Create employment record. REQUIRED before salary!",
        "parameters": {
            "type": "object",
            "properties": {
                "employee": {"type": "object", "description": "{id: employee_id}"},
                "startDate": {"type": "string", "description": "YYYY-MM-DD"}
            },
            "required": ["employee", "startDate"]
        }
    },
    "list_employments": {
        "name": "list_employments",
        "description": "Check if employee has active employment",
        "parameters": {
            "type": "object",
            "properties": {"employeeId": {"type": "string"}}
        }
    },
    "update_employee": {
        "name": "update_employee",
        "description": "Update employee data",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_id": {"type": "integer"},
                "data": {"type": "object"}
            },
            "required": ["employee_id", "data"]
        }
    },
    "list_customers": {
        "name": "list_customers",
        "description": "List/search customers. If task mentions org number, search by organizationNumber to find exact customer!",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "organizationNumber": {"type": "string", "description": "Norwegian org number - use when task specifies org.nr/nº org"}
            }
        }
    },
    "create_customer": {
        "name": "create_customer",
        "description": "Create customer. Put the email in 'email' field (main contact). Only use invoiceEmail if task explicitly mentions 'invoice email' separately.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string", "description": "Main contact email - use this for most cases"},
                "invoiceEmail": {"type": "string", "description": "Only if task specifies separate invoice email"},
                "phoneNumber": {"type": "string"},
                "organizationNumber": {"type": "string"},
                "postalAddress": {"type": "object", "description": "{addressLine1: 'Street 123', postalCode: '1234', city: 'Oslo'}"}
            },
            "required": ["name"]
        }
    },
    "update_customer": {
        "name": "update_customer",
        "description": "Update customer",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "integer"},
                "data": {"type": "object"}
            },
            "required": ["customer_id", "data"]
        }
    },
    "list_suppliers": {
        "name": "list_suppliers",
        "description": "List/search suppliers. ALWAYS verify org number matches task! If task mentions org number, search by organizationNumber.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "organizationNumber": {"type": "string", "description": "Norwegian org number - use when task specifies Org.-Nr/org.nr"}
            }
        }
    },
    "create_supplier": {
        "name": "create_supplier",
        "description": "Create supplier. Put the email in 'email' field (main contact). Only use invoiceEmail if task explicitly mentions 'invoice email' separately.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string", "description": "Main contact email - use this for most cases"},
                "invoiceEmail": {"type": "string", "description": "Only if task specifies separate invoice email"},
                "organizationNumber": {"type": "string"},
                "phoneNumber": {"type": "string"},
                "postalAddress": {"type": "object", "description": "{addressLine1: 'Street 123', postalCode: '1234', city: 'Oslo'}"}
            },
            "required": ["name"]
        }
    },
    "update_supplier": {
        "name": "update_supplier",
        "description": "Update supplier",
        "parameters": {
            "type": "object",
            "properties": {
                "supplier_id": {"type": "integer"},
                "data": {"type": "object"}
            },
            "required": ["supplier_id", "data"]
        }
    },
    "list_products": {
        "name": "list_products",
        "description": "List/search products. If task mentions product number like (1234), search by number NOT name!",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "number": {"type": "string", "description": "Product number/code - use this when task mentions numbers in parentheses like (1234)"}
            }
        }
    },
    "create_product": {
        "name": "create_product",
        "description": "Create product with price and VAT",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "number": {"type": "string", "description": "Product number/code"},
                "priceExcludingVatCurrency": {"type": "number"},
                "priceIncludingVatCurrency": {"type": "number"},
                "vatType": {"type": "object", "description": "{id: vat_type_id}"}
            },
            "required": ["name"]
        }
    },
    "update_product": {
        "name": "update_product",
        "description": "Update product",
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {"type": "integer"},
                "data": {"type": "object"}
            },
            "required": ["product_id", "data"]
        }
    },
    "list_orders": {
        "name": "list_orders",
        "description": "List orders. REQUIRED: orderDateFrom, orderDateTo",
        "parameters": {
            "type": "object",
            "properties": {
                "customerId": {"type": "string"},
                "orderDateFrom": {"type": "string", "description": "YYYY-MM-DD"},
                "orderDateTo": {"type": "string", "description": "YYYY-MM-DD"}
            },
            "required": ["orderDateFrom", "orderDateTo"]
        }
    },
    "create_order": {
        "name": "create_order",
        "description": "Create order with order lines. CRITICAL VAT RULES: 1) Call list_vat_types first! 2) For standard 25% VAT: use vatType where percentage=25. 3) For 0%/exempt/no VAT: use vatType where percentage=0 AND name contains 'Avgiftsfri' or 'Fritatt' (NOT 'TILB' or 'Tilbakeføring'). 4) NEVER use special codes like TILB-1!",
        "parameters": {
            "type": "object",
            "properties": {
                "customer": {"type": "object", "description": "{id: customer_id}"},
                "orderDate": {"type": "string"},
                "deliveryDate": {"type": "string"},
                "orderLines": {"type": "array", "description": "[{product:{id}, count, unitPriceExcludingVatCurrency, vatType:{id}}] - vatType MUST be from list_vat_types! Use percentage=0 types for exempt, NOT special codes!"}
            },
            "required": ["customer", "orderDate"]
        }
    },
    "invoice_order": {
        "name": "invoice_order",
        "description": "Convert order to invoice",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "integer"},
                "invoice_date": {"type": "string", "description": "YYYY-MM-DD"}
            },
            "required": ["order_id"]
        }
    },
    "list_invoices": {
        "name": "list_invoices",
        "description": "List invoices. CRITICAL: 'invoiceNumber' is the external invoice number (e.g., 1, 2, 1001) referenced in bank statements like 'Faktura 1001'. Match by invoiceNumber, NOT by the internal ID!",
        "parameters": {
            "type": "object",
            "properties": {
                "customerId": {"type": "string"},
                "invoiceDateFrom": {"type": "string", "description": "Use 2020-01-01"},
                "invoiceDateTo": {"type": "string", "description": "Use 2030-12-31"}
            },
            "required": ["invoiceDateFrom", "invoiceDateTo"]
        }
    },
    "get_invoice": {
        "name": "get_invoice",
        "description": "Get invoice details",
        "parameters": {
            "type": "object",
            "properties": {"invoice_id": {"type": "integer"}},
            "required": ["invoice_id"]
        }
    },
    "send_invoice": {
        "name": "send_invoice",
        "description": "Send invoice to customer via email",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_id": {"type": "integer"},
                "send_type": {"type": "string", "description": "EMAIL (default) or other"}
            },
            "required": ["invoice_id"]
        }
    },
    "list_payment_types": {
        "name": "list_payment_types",
        "description": "List payment types. Returns _recommended_incoming_payment_type_id for customer invoice payments. Use that ID for paymentTypeId in register_payment.",
        "parameters": {"type": "object", "properties": {}}
    },
    "register_payment": {
        "name": "register_payment",
        "description": "Register payment on invoice. For FULL payment, use invoice's 'balance' or 'amount' field as paymentAmount. Get paymentTypeId from list_payment_types._recommended_incoming_payment_type_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_id": {"type": "integer"},
                "paymentDate": {"type": "string"},
                "paymentAmount": {"type": "number", "description": "Use invoice balance/amount for full payment"},
                "paymentTypeId": {"type": "integer"}
            },
            "required": ["invoice_id", "paymentDate", "paymentAmount", "paymentTypeId"]
        }
    },
    "create_credit_note": {
        "name": "create_credit_note",
        "description": "Create credit note (query params!)",
        "parameters": {
            "type": "object",
            "properties": {
                "invoice_id": {"type": "integer"},
                "date": {"type": "string"},
                "comment": {"type": "string"},
                "credit_note_email": {"type": "string"}
            },
            "required": ["invoice_id", "date"]
        }
    },
    "list_projects": {
        "name": "list_projects",
        "description": "List/search projects",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}}
        }
    },
    "create_project": {
        "name": "create_project",
        "description": "Create project. startDate REQUIRED! Note: budget cannot be set via API.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "projectManager": {"type": "object", "description": "{id: employee_id}"},
                "startDate": {"type": "string", "description": "YYYY-MM-DD REQUIRED"},
                "endDate": {"type": "string"},
                "customer": {"type": "object", "description": "{id: customer_id}"},
                "isInternal": {"type": "boolean", "description": "Internal project (no customer)"}
            },
            "required": ["name", "projectManager", "startDate"]
        }
    },
    "update_project": {
        "name": "update_project",
        "description": "Update project. Note: budget field is NOT supported by API - don't include it!",
        "parameters": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "data": {"type": "object"}
            },
            "required": ["project_id", "data"]
        }
    },
    "create_timesheet_entry": {
        "name": "create_timesheet_entry",
        "description": "Register hours on project activity",
        "parameters": {
            "type": "object",
            "properties": {
                "project": {"type": "object"},
                "activity": {"type": "object"},
                "employee": {"type": "object"},
                "date": {"type": "string"},
                "hours": {"type": "number"}
            },
            "required": ["project", "activity", "employee", "date", "hours"]
        }
    },
    "list_activities": {
        "name": "list_activities",
        "description": "List activities for timesheet",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}}
        }
    },
    "create_activity": {
        "name": "create_activity",
        "description": "Create activity. activityType must be INTEGER: 1=GENERAL, 2=PROJECT_HOURLY_RATE, 3=PROJECT_SPECIFIC. Use 1 for general activities. Activities are standalone - use timesheet entries to link work to projects.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "activityType": {"type": "integer", "description": "REQUIRED INTEGER: 1=GENERAL, 2=PROJECT_HOURLY_RATE, 3=PROJECT_SPECIFIC"}
            },
            "required": ["name", "activityType"]
        }
    },
    "list_departments": {
        "name": "list_departments",
        "description": "List departments",
        "parameters": {"type": "object", "properties": {}}
    },
    "create_department": {
        "name": "create_department",
        "description": "Create department",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "departmentNumber": {"type": "string"}
            },
            "required": ["name"]
        }
    },
    "update_department": {
        "name": "update_department",
        "description": "Update department",
        "parameters": {
            "type": "object",
            "properties": {
                "department_id": {"type": "integer"},
                "data": {"type": "object"}
            },
            "required": ["department_id", "data"]
        }
    },
    "list_accounts": {
        "name": "list_accounts",
        "description": "Find ledger account by EXACT number from the prompt. If prompt says 'konto 4300', search number='4300'. NEVER guess account numbers!",
        "parameters": {
            "type": "object",
            "properties": {"number": {"type": "string", "description": "EXACT account number from prompt (e.g., '4300', '7000', '6300')"}}
        }
    },
    "list_vat_types": {
        "name": "list_vat_types",
        "description": "List VAT types",
        "parameters": {"type": "object", "properties": {}}
    },
    "list_postings": {
        "name": "list_postings",
        "description": "List ledger postings. dateFrom/dateTo auto-added if missing. Can filter by invoiceId, supplierId, voucherId, accountId.",
        "parameters": {
            "type": "object",
            "properties": {
                "dateFrom": {"type": "string", "description": "YYYY-MM-DD (default: 2025-01-01)"},
                "dateTo": {"type": "string", "description": "YYYY-MM-DD (default: 2026-12-31)"},
                "invoiceId": {"type": "integer", "description": "Filter by customer invoice"},
                "supplierId": {"type": "integer"},
                "voucherId": {"type": "integer"},
                "accountId": {"type": "integer"}
            }
        }
    },
    "analyze_expense_changes": {
        "name": "analyze_expense_changes",
        "description": "HELPER: Compares expense accounts between two periods and returns top N accounts with biggest increase. Use this for analysis tasks!",
        "parameters": {
            "type": "object",
            "properties": {
                "period1_from": {"type": "string", "description": "First period start date YYYY-MM-DD"},
                "period1_to": {"type": "string", "description": "First period end date YYYY-MM-DD"},
                "period2_from": {"type": "string", "description": "Second period start date YYYY-MM-DD"},
                "period2_to": {"type": "string", "description": "Second period end date YYYY-MM-DD"},
                "top_n": {"type": "integer", "description": "Number of top accounts to return (default 3)"},
                "account_from": {"type": "integer", "description": "Account range start (default 4000)"},
                "account_to": {"type": "integer", "description": "Account range end (default 8999)"}
            },
            "required": ["period1_from", "period1_to", "period2_from", "period2_to"]
        }
    },
    "create_voucher": {
        "name": "create_voucher",
        "description": "Create voucher. STOP! Did you extract the EXACT account number from the prompt? 'konto 4300' = use 4300, 'conta 7300' = use 7300. NEVER guess! Call list_accounts(number='XXXX') first to get the ID for that EXACT account number.",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string"},
                "description": {"type": "string"},
                "postings": {"type": "array", "description": "[{account:{id}, amountGross:X, amountGrossCurrency:X, row:N, vatType:{id}, department:{id}}] - row must start at 1"}
            },
            "required": ["date", "postings"]
        }
    },
    "reverse_voucher": {
        "name": "reverse_voucher",
        "description": "Reverse a voucher",
        "parameters": {
            "type": "object",
            "properties": {
                "voucher_id": {"type": "integer"},
                "date": {"type": "string"}
            },
            "required": ["voucher_id", "date"]
        }
    },
    "create_travel_expense": {
        "name": "create_travel_expense",
        "description": "Create travel expense. travelDetails with departureDate/returnDate/destination is AUTO-ADDED for per diem support.",
        "parameters": {
            "type": "object",
            "properties": {
                "employee": {"type": "object", "description": "{id: employee_id}"},
                "title": {"type": "string"},
                "travelDetails": {"type": "object", "description": "{departureDate: 'YYYY-MM-DD', returnDate: 'YYYY-MM-DD', destination: 'city name'}"}
            },
            "required": ["employee"]
        }
    },
    "create_travel_cost": {
        "name": "create_travel_cost",
        "description": "Add cost to travel expense. Use list_cost_categories and list_travel_payment_types first!",
        "parameters": {
            "type": "object",
            "properties": {
                "travelExpense": {"type": "object", "description": "{id: expense_id}"},
                "costCategory": {"type": "object", "description": "{id: category_id} - from list_cost_categories"},
                "paymentType": {"type": "object", "description": "{id: type_id} - from list_travel_payment_types"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "amountCurrencyIncVat": {"type": "number", "description": "Amount including VAT"}
            },
            "required": ["travelExpense", "costCategory", "paymentType", "date", "amountCurrencyIncVat"]
        }
    },
    "create_mileage_allowance": {
        "name": "create_mileage_allowance",
        "description": "Add mileage to travel expense",
        "parameters": {
            "type": "object",
            "properties": {
                "travelExpense": {"type": "object", "description": "{id: expense_id}"},
                "date": {"type": "string"},
                "km": {"type": "number"},
                "rateType": {"type": "object"},
                "departure": {"type": "string"},
                "destination": {"type": "string"}
            },
            "required": ["travelExpense", "date", "km"]
        }
    },
    "create_per_diem": {
        "name": "create_per_diem",
        "description": "Add per diem compensation. Required: location. Optional: count (days), rateType, overnightAccommodation",
        "parameters": {
            "type": "object",
            "properties": {
                "travelExpense": {"type": "object", "description": "{id: expense_id}"},
                "location": {"type": "string", "description": "Required - location name"},
                "count": {"type": "integer", "description": "Number of days"},
                "rate": {"type": "number", "description": "Daily rate if overriding"}
            },
            "required": ["travelExpense", "location"]
        }
    },
    "list_cost_categories": {
        "name": "list_cost_categories",
        "description": "List travel expense cost categories (flight, taxi, hotel, etc.)",
        "parameters": {"type": "object", "properties": {}}
    },
    "list_travel_payment_types": {
        "name": "list_travel_payment_types",
        "description": "List travel payment types (paid by employee, company card, etc.)",
        "parameters": {"type": "object", "properties": {}}
    },
    "deliver_travel_expense": {
        "name": "deliver_travel_expense",
        "description": "Submit travel expense for approval",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "Travel expense ID"}
            },
            "required": ["id"]
        }
    },
    "list_salary_types": {
        "name": "list_salary_types",
        "description": "List salary types (base, bonus, etc.)",
        "parameters": {"type": "object", "properties": {}}
    },
    "create_employment_details": {
        "name": "create_employment_details",
        "description": "Set salary, work hours, and employment percentage. AFTER creating employment! Use annualSalary for fixed salary. shiftDurationHours for daily work hours. DO NOT include employmentType field!",
        "parameters": {
            "type": "object",
            "properties": {
                "employment": {"type": "object", "description": "{id: employment_id} - required"},
                "date": {"type": "string", "description": "Start date YYYY-MM-DD"},
                "percentageOfFullTimeEquivalent": {"type": "number", "description": "100 for full-time, 80 for 80%, etc."},
                "shiftDurationHours": {"type": "number", "description": "Daily work hours (e.g., 7.5 for full-time, 6.0 for 80%)"},
                "annualSalary": {"type": "number", "description": "Annual salary in NOK (use this for fixed salary)"},
                "hourlyWage": {"type": "number", "description": "Hourly wage if applicable"},
                "remunerationType": {"type": "string", "description": "MONTHLY_WAGE, HOURLY_WAGE, COMMISION_PERCENTAGE, FEE, PIECEWORK_WAGE"},
                "workingHoursScheme": {"type": "string", "description": "NOT_SHIFT (standard), ROUND_THE_CLOCK, SHIFT_365, etc."},
                "occupationCode": {"type": "object", "description": "{id: code_id} - from /employee/employment/occupationCode"}
            },
            "required": ["employment", "date"]
        }
    },
    "create_salary_transaction": {
        "name": "create_salary_transaction",
        "description": "Process payroll. Employee needs employment first!",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string"},
                "year": {"type": "integer"},
                "month": {"type": "integer"},
                "payslips": {"type": "array", "description": "[{employee:{id}, specifications:[{salaryType:{id}, amount, count, rate}]}]"}
            },
            "required": ["date", "year", "month", "payslips"]
        }
    },
    "create_accounting_dimension": {
        "name": "create_accounting_dimension",
        "description": "Create custom accounting dimension",
        "parameters": {
            "type": "object",
            "properties": {"dimensionName": {"type": "string"}},
            "required": ["dimensionName"]
        }
    },
    "create_accounting_dimension_value": {
        "name": "create_accounting_dimension_value",
        "description": "Create value for dimension",
        "parameters": {
            "type": "object",
            "properties": {
                "displayName": {"type": "string"},
                "dimensionIndex": {"type": "integer", "description": "1, 2, or 3"}
            },
            "required": ["displayName", "dimensionIndex"]
        }
    },
    "list_accounting_dimensions": {
        "name": "list_accounting_dimensions",
        "description": "List custom dimensions",
        "parameters": {"type": "object", "properties": {}}
    },
    "list_accounting_dimension_values": {
        "name": "list_accounting_dimension_values",
        "description": "List dimension values",
        "parameters": {
            "type": "object",
            "properties": {"dimensionIndex": {"type": "integer"}}
        }
    },
    "api_request": {
        "name": "api_request",
        "description": "Generic API request. Endpoint WITHOUT /v2 prefix (e.g., /address/123)",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                "endpoint": {"type": "string", "description": "Endpoint path WITHOUT /v2 prefix"},
                "params": {"type": "object"},
                "data": {"type": "object"}
            },
            "required": ["method", "endpoint"]
        }
    }
}

# =============================================================================
# MINIMAL SYSTEM PROMPT - Task-specific context added dynamically
# =============================================================================

BASE_SYSTEM_PROMPT_TEMPLATE = """You are a Tripletex accounting agent. Execute tasks using EXACT values from the prompt.

## ABSOLUTE CRITICAL RULES - READ THESE CAREFULLY!

1. **USE EXACT VALUES FROM PROMPT/FILE - NEVER GUESS!**
   - If you see "konto 4300" in the prompt → use account 4300 (NOT 6340, NOT 7000!)
   - If you see "conta 7300" in the file → use account 7300
   - If you see "Konto 6860" → use account 6860
   - The prompt/file already tells you EXACTLY what to use - extract these values!
   - STOP and READ the prompt again before creating anything!

2. **EXTRACT NUMBERS FROM PROMPT TEXT:**
   Look for patterns like:
   - "konto 4300" / "conta 7300" / "account 6860" / "Konto 7100" → account number
   - "5900 NOK" / "kr 1000" / "amount: 5000" → amount value
   - "25% mva" / "uten mva" / "sin IVA" → VAT handling
   - The EXACT numbers in the prompt are your data - USE THEM!

3. **VERIFY BEFORE CREATING:**
   - list_accounts(number="XXXX") where XXXX = EXACT number from prompt
   - Use the returned account ID - NEVER substitute another account!

4. **userType for employees:**
   - "admin"/"administrator"/"kontoadministrator"/"Verwalter"/"administrateur"/"administrador"/"gerente"/"kontoansvarlig"/"systemadministrator" → userType: "EXTENDED"
   - Everyone else → userType: "NO_ACCESS"

5. **ACT FAST!** Complete in 5-7 iterations max. Don't overthink - just do it!

## TODAY: {today}

## EXPENSE ACCOUNT MAPPING (ONLY when account NOT specified in prompt!)

When prompt does NOT specify an account number, map by content:
- Software/Programvare/Lisens → 6860
- Office supplies/Kontorrekvisita → 6340
- Phone/Telefon/Mobil → 6900
- Rent/Leie/Husleie → 6300
- Consulting/Konsulent/Rådgivning → 6700
- Equipment/Utstyr/Verktøy → 6500
- Marketing/Markedsføring/Reklame → 7300
- Travel/Reise → 7100
- Insurance/Forsikring → 6360

BUT IF PROMPT SAYS "konto XXXX" → USE XXXX! The prompt is ALWAYS right!

## VAT RULES - CRITICAL DISTINCTION!

**SALES (invoices, orders) = OUTPUT VAT (vat25TypeId from get_context)**
**EXPENSES/PURCHASES (costs, supplier invoices, travel) = INPUT VAT (vat25InputTypeId from get_context)**

**For 0% VAT ("sin IVA"/"without VAT"/"uten mva"/"exento"/"exempt"/"fritt"):**
- get_context returns vat0TypeId - USE THIS in orderLines!
- vatType: {{id: vat0TypeId}} for each order line

**For vouchers WITH VAT (2 postings for bank/card EXPENSES) - USE INPUT VAT!:**
postings: [{{account:{{id: EXPENSE_ID}}, amountGross: TOTAL, vatType:{{id: vat25InputTypeId}}, row: 1}},
           {{account:{{id: BANK_ID}}, amountGross: -TOTAL, row: 2}}]

**For SUPPLIER INVOICES (3 postings) - NO vatType needed, explicit VAT posting:**
- row 1: Expense account, NET=gross/1.25, DEBIT
- row 2: VAT 2710, VAT=gross×0.2, DEBIT
- row 3: Supplier 2400, -GROSS, CREDIT with supplier:{{id}}

## CUSTOMER/SUPPLIER LEDGER ACCOUNTS - CRITICAL!

**Account 1500 (Kundefordringer/Customer receivables):**
- When posting to account 1500, you MUST include customer:{{id: customer_id}} in the posting!
- This links the receivable to a specific customer
- Error "Kunde mangler" means customer reference is missing

**Account 2400 (Leverandørgjeld/Supplier payables):**
- When posting to account 2400, you MUST include supplier:{{id: supplier_id}} in the posting!
- This links the payable to a specific supplier

**Example voucher with customer receivables:**
postings: [
  {{account:{{id: CUSTOMER_ACCT_1500}}, amountGross: 50, customer:{{id: CUSTOMER_ID}}, row: 1}},
  {{account:{{id: REVENUE_ACCT}}, amountGross: -50, row: 2}}
]

## CORRECTIONS

1. **WRONG ACCOUNT**: Reverse → Create NEW voucher with CORRECT account from prompt!
2. **DUPLICATE**: Just REVERSE (no new voucher needed)
3. **WRONG AMOUNT**: Reverse → Create NEW voucher with CORRECT amount
4. **MISSING VAT**: Reverse → Create NEW 3-posting voucher: expense(net) + VAT 2710(net×0.25) + bank(-net×1.25)

## PAYMENTS

1. list_invoices → find by amount/customer
2. get_context → use incomingPaymentTypeId for customer payments
3. register_payment with invoice balance and incomingPaymentTypeId
"""

# Task-specific context snippets loaded based on detected task type
TASK_CONTEXT = {
    "invoice": """
## INVOICE TASK - FAST WORKFLOW

1. get_context → get vat0TypeId for 0% VAT, vat25TypeId for 25% OUTPUT VAT (sales)
2. list_customers (by organizationNumber if org.nr specified)
3. If no customer found → create_customer with name, organizationNumber, isCustomer=true
4. list_products OR create_product with vatType (use vat0TypeId or vat25TypeId from context!)
5. **CRITICAL for "sin IVA"/"without VAT":** Use vat0TypeId from get_context in orderLines!
6. create_order with customer, orderDate, orderLines (include vatType:{id: vat0TypeId} for 0% VAT!)
7. invoice_order
8. send_invoice (if "send"/"envía"/"envoyer" mentioned)

**VAT TYPE SELECTION FOR SALES (CRITICAL!):**
- get_context returns vat0TypeId (0% exempt) and vat25TypeId (25% OUTPUT/utgående)
- For SALES orders/invoices, use OUTPUT VAT (utgående avgift), NOT INPUT VAT (inngående)
- vat25TypeId from get_context is OUTPUT VAT - safe to use for sales
- If list_vat_types needed, pick type where:
  - percentage=25 AND name contains "utgående" (output) - NOT "inngående" (input)
  - NEVER use types with "inngående" or "fradrag" for sales - they're for purchases!
  - NEVER use ID 0 or types with "TILB" in name - they cause errors!
""",
    "employee": """
## EMPLOYEE ONBOARDING - FULL WORKFLOW

**Step 1: Create Department** (if needed)
- create_department with name

**Step 2: Create Employee**
- Extract: firstName, lastName, dateOfBirth, email from prompt/PDF
- create_employee with: firstName, lastName, dateOfBirth, department:{id}, userType
- userType: "EXTENDED" if ANY of these appear: admin, administrator, kontoadministrator, Verwalter, administrateur, administrador, gerente, kontoansvarlig, systemadministrator
- userType: "NO_ACCESS" for regular employees

**Step 3: Create Employment**
- create_employment with: employee:{id}, startDate

**Step 4: Set Salary and Work Schedule**
- create_employment_details with:
  - employment: {id: employment_id}
  - date: start date
  - percentageOfFullTimeEquivalent: 100 for full-time, 80 for 80%, etc.
  - shiftDurationHours: daily work hours (e.g., 6.0 for "6 timer per dag")
  - annualSalary: annual salary in NOK (NOT annualSalaryAmount!)
  - remunerationType: "MONTHLY_WAGE" for fixed salary
  - workingHoursScheme: "NOT_SHIFT" for standard hours
- DO NOT include employmentType field (it causes errors)

IMPORTANT: Employment details is SEPARATE from employment creation!
""",
    "supplier_invoice": """
## SUPPLIER INVOICE with VAT

Extract: supplier name, org number, expense account (if specified), gross amount, date
Calculate: Net = Gross/1.25, VAT = Gross*0.2

**EXPENSE ACCOUNT MAPPING (CRITICAL!):**
- If account number specified in invoice/prompt → use THAT account
- Software/License/Programvare/Lisens → 6860 (Data/EDB-kostnader)
- Office supplies/Kontorrekvisita → 6340
- Travel/Reise → 7100-7199
- Phone/Telefon → 6900
- Rent/Leie/Husleie → 6300
- Consulting/Konsulent/Rådgivning → 6700
- Equipment/Utstyr → 6500
- Marketing/Markedsføring → 7300
- Insurance/Forsikring → 6360
- Accounting/Regnskap → 6540

Create 3-posting voucher:
- row 1: Expense account (correct one based on content), amount=NET
- row 2: VAT 2710, amount=VAT
- row 3: Supplier 2400, amount=-GROSS, supplier:{id}
""",
    "salary": """
## SALARY - USE VOUCHER METHOD

1. list_accounts for: 5000 (salary), 5001 (bonus), 1920 (bank)
2. create_voucher:
   - row 1: 5000, +BASE_SALARY
   - row 2: 5001, +BONUS (if any)
   - row 3: 1920, -TOTAL (negative = credit)
Sum must = 0
""",
    "travel": """
## TRAVEL EXPENSE with PER DIEM

**CRITICAL: EXTRACT DESTINATION FROM THE PROMPT!**
- The task will specify the destination city (e.g., "reise til Bergen", "viaje a Madrid", "Reise nach München")
- Use this city as BOTH:
  - travelDetails.destination (in create_travel_expense)
  - location (in create_per_diem)

**WORKFLOW:**
1. **create_travel_expense** with employee:{id} and title
   - travelDetails is AUTO-ADDED with departureDate/returnDate/destination
   - Pass destination explicitly if mentioned in task!

2. **Add costs** with create_travel_cost (flight, taxi, hotel)
   - First call list_cost_categories and list_travel_payment_types
   - Match cost type to category (flybilletter→flight, taxi→taxi, hotell→hotel)

3. **Add per diem** with create_per_diem:
   - travelExpense: {id: X}
   - **location**: MUST be the destination city from the task! (NOT Oslo!)
   - count: number of days
   - rate: daily rate if specified
   - overnightAccommodation: "HOTEL" if overnight stay mentioned

4. **DELIVER** with deliver_travel_expense when done - THIS IS REQUIRED!

**EXAMPLE for "5 dager i Bergen, 800 kr per dag":**
- create_travel_expense: employee:{id}, title:"Bergen trip"
- create_per_diem: travelExpense:{id}, location:"Bergen", count:5, rate:800
- deliver_travel_expense: {id: expense_id}
""",
    "project_invoice": """
## PROJECT INVOICING
NO /invoice/projectInvoice endpoint!
1. Register timesheet if needed
2. Create ORDER with customer, orderLines (hours×rate or fixedPrice×%)
3. PUT /order/{id}/:invoice?invoiceDate=YYYY-MM-DD
""",
    "voucher": """
## VOUCHER TASK - CRITICAL: USE EXACT ACCOUNT NUMBERS!

**STEP 1: EXTRACT EXACT ACCOUNT FROM PROMPT!**
- "konto 6300" → account number = 6300
- "conta 7300" → account number = 7300
- "Konto 4300" → account number = 4300
- NEVER substitute another account! The prompt specifies EXACTLY which account to use!

**STEP 2: GET ACCOUNT ID**
- list_accounts(number="6300") → get the account ID
- Use THAT ID in the voucher!

**STEP 3: CREATE VOUCHER**
- get_context for vat25InputTypeId (for EXPENSE VAT - INPUT VAT, not OUTPUT!)
- create_voucher with exact account

For bank/card expense WITH VAT (use INPUT VAT for expenses!):
postings: [
  {account:{id: EXPENSE_ID}, amountGross: GROSS, amountGrossCurrency: GROSS, vatType:{id: vat25InputTypeId}, row: 1},
  {account:{id: BANK_1920_ID}, amountGross: -GROSS, amountGrossCurrency: -GROSS, row: 2}
]

For supplier invoice (3 postings):
- row 1: Expense account NET (gross/1.25)
- row 2: VAT 2710 amount (gross*0.2)
- row 3: Supplier 2400 -GROSS with supplier:{id}
""",
    "dimension": """
## CUSTOM DIMENSIONS
1. create_accounting_dimension: {dimensionName: "X"} → returns dimensionIndex
2. create_accounting_dimension_value: {displayName: "Y", dimensionIndex: 1}
3. Use in voucher posting: freeAccountingDimension1:{id: value_id}
""",
    "bank_reconciliation": """
## BANK RECONCILIATION - CRITICAL MATCHING RULES

**STEP 1: Parse CSV and extract transaction details:**
- "Innbetaling fra [CUSTOMER] / Faktura [NUMBER]" = CUSTOMER PAYMENT - extract both customer name AND invoice number!
- "Betaling Leverandor [SUPPLIER]" = SUPPLIER PAYMENT - extract supplier name!
- "Bankgebyr" = BANK FEE (account 7770)
- "Skattetrekk" = TAX WITHHOLDING (account 2600)
- "Renteinntekter" = INTEREST INCOME (account 8050)

**STEP 2: Get reference data ONCE:**
- get_context → note vat25TypeId AND incomingPaymentTypeId for customer payments!
- list_invoices with full date range → CRITICAL: note invoiceNumber field for each invoice!
- list_suppliers → note supplier names and IDs
- list_customers → note customer names and IDs

**STEP 3: CUSTOMER PAYMENTS - CRITICAL MATCHING!**
The CSV says "Innbetaling fra Moe AS / Faktura 1001" - you MUST match BOTH:
1. Customer name: "Moe AS" must match customer.name on the invoice
2. Invoice number: "1001" must match invoiceNumber field (NOT the internal ID!)

**MATCHING ALGORITHM:**
For each customer payment in CSV:
1. Extract invoice number from "Faktura XXXX" (e.g., "Faktura 1001" → 1001)
2. Find invoice where invoiceNumber matches (NOT the ID!)
3. Verify customer name matches (fuzzy match OK - "Moe AS" = "Moe AS")
4. register_payment(invoice_id, paymentDate, paymentAmount, paymentTypeId)

**SUPPLIER PAYMENTS** (voucher - 2 postings, NO VAT):
1. Find supplier by name in list_suppliers (match "Leverandor X" to supplier name)
2. list_accounts(number="2400") → supplier account
3. list_accounts(number="1920") → bank account
4. create_voucher:
   - row 1: account 2400, +amount, supplier:{id: supplier_id}
   - row 2: account 1920, -amount

**BANK FEES** (Bankgebyr):
- list_accounts(number="7770") → bank fee account
- create_voucher: debit 7770, credit 1920

**TAX WITHHOLDING** (Skattetrekk):
- list_accounts(number="2600") → tax account
- If outgoing: debit 2600, credit 1920
- If incoming: debit 1920, credit 2600

**INTEREST INCOME** (Renteinntekter):
- list_accounts(number="8050") → interest income account
- create_voucher: debit 1920, credit 8050 (negative)
""",
    "year_end": """
## YEAR-END / DEPRECIATION

1. list_accounts for needed accounts (6010 expense, 1209 accumulated, etc.)
2. Calculate: Depreciation = Asset Value / Years
3. create_voucher per asset:
   - row 1: 6010 expense, +depreciation
   - row 2: 1209 accumulated, -depreciation

Tax provision: expense 8700, liability 2920
""",
    "correction": """
## LEDGER CORRECTION - FIX VOUCHER ERRORS

**CRITICAL: READ THE PROMPT FOR EXACT ACCOUNT NUMBERS!**
- The prompt tells you EXACTLY which account to use!
- "konto 7300" → use account 7300
- "conta 6860" → use account 6860
- NEVER guess or substitute - USE THE EXACT NUMBER FROM THE PROMPT!

**WORKFLOW:**
1. list_postings to find the wrong voucher
2. reverse_voucher(voucher_id, date)
3. create_voucher with CORRECT values from prompt
4. For duplicate: ONLY reverse (no new voucher)

**CORRECTION TYPES:**

**WRONG ACCOUNT**: Reverse → Create with CORRECT account (READ FROM PROMPT!)

**DUPLICATE**: ONLY reverse_voucher - no new voucher!

**WRONG AMOUNT**: Reverse → Create with CORRECT amount (from prompt)

**MISSING VAT** (IVA em falta / VAT mangler / fehlende MwSt):
- Original was: expense X, bank -X (MISSING VAT!)
- Correct is 3 postings:
  - row 1: expense account, NET = X
  - row 2: VAT 2710, VAT = X × 0.25
  - row 3: bank 1920, -TOTAL = -(X × 1.25)
- Example: X=5900 → NET=5900, VAT=1475, TOTAL=7375
""",
    "currency_agio": """
## FOREIGN CURRENCY INVOICE - AGIO (Exchange Gain/Loss)

When customer pays in foreign currency and rate changed:
1. Original invoice at rate X NOK/EUR → amount in NOK
2. Payment received at rate Y NOK/EUR → different amount
3. Difference = AGIO (gain if Y > X, loss if Y < X)

**AGIO ACCOUNTS:**
- 8060 = Valutagedvinst (exchange gain) - use when Y > X
- 8160 = Valutatap (exchange loss) - use when Y < X

**WORKFLOW:**
1. list_customers - find customer by org number
2. list_invoices - find the invoice
3. Get invoice details: amount, balance
4. Calculate: payment_nok = original_amount_eur × new_rate
5. register_payment with payment_nok
6. Calculate agio = (new_rate - old_rate) × amount_eur
7. create_voucher for agio:
   - If GAIN (new rate higher): DEBIT 1920 (bank), CREDIT 8060
   - If LOSS (new rate lower): DEBIT 8160, CREDIT 1920 (bank)

**EXAMPLE for 10781 EUR, old=11.03, new=11.41:**
- Original: 10781 × 11.03 = 118,916.43 NOK
- Payment: 10781 × 11.41 = 123,015.21 NOK
- Agio (gain): 4098.78 NOK
- Voucher: 1920 DEBIT +4098.78, 8060 CREDIT -4098.78
""",
    "analysis": """
## EXPENSE ANALYSIS TASK - USE analyze_expense_changes!

**CRITICAL: DO NOT loop through ledger/posting queries! Use the analyze_expense_changes helper!**

When asked to find accounts with biggest increase/decrease between periods:

1. Call analyze_expense_changes ONCE with:
   - period1_from, period1_to: First period date range
   - period2_from, period2_to: Second period date range
   - top_n: Number of accounts to return (default 3)
   - account_from, account_to: Account range (default 4000-8999 for expenses)

2. The tool returns the top N accounts with biggest changes - NO further queries needed!

3. If task asks to create a voucher/booking for the top account:
   - Use the account returned by analyze_expense_changes
   - Create voucher with that account

**EXAMPLE TASK:** "Find account with biggest increase in January vs February, then book 10000 to it"

1. analyze_expense_changes(period1_from="2026-01-01", period1_to="2026-01-31",
                          period2_from="2026-02-01", period2_to="2026-02-28", top_n=1)
   → Returns account 7100 with biggest increase

2. list_accounts(number="7100") → get account ID

3. create_voucher with account 7100

DO NOT repeatedly call list_postings or api_request for /ledger/posting! This wastes iterations!
""",
    "late_fee": """
## LATE FEE / PURREGEBYR / FRAIS DE RAPPEL

**WORKFLOW:**
1. list_invoices → Find the overdue invoice (check invoiceDueDate vs today, balance > 0)
2. Get customer ID from the overdue invoice
3. Create VOUCHER for late fee (journal entry):
   - list_accounts(number="1500") → customer receivables account ID
   - list_accounts(number="3400") → late fee revenue account ID
   - create_voucher with 2 postings:
     - row 1: Account 1500, +FEE, customer:{id: CUSTOMER_ID}  ← CRITICAL!
     - row 2: Account 3400 (revenue), -FEE
4. Create INVOICE for the late fee:
   - create_product for late fee (vatType 0% exempt)
   - create_order with customer, orderLines for late fee product
   - invoice_order
   - send_invoice (if required)
5. Register partial payment on overdue invoice:
   - list_payment_types
   - register_payment with invoice_id, paymentDate, paymentAmount, paymentTypeId

**CRITICAL: Account 1500 requires customer reference!**
When posting to account 1500 (Kundefordringer/Customer receivables), you MUST include:
customer: {id: CUSTOMER_ID} in the posting!

**Example voucher for 50 NOK late fee:**
create_voucher({
  date: "2026-03-22",
  description: "Late fee",
  postings: [
    {account: {id: 1500_ID}, amountGross: 50, customer: {id: CUST_ID}, row: 1},
    {account: {id: 3400_ID}, amountGross: -50, row: 2}
  ]
})
"""
}


class AccountingAgentV2:
    """Optimized agent with dynamic tool loading."""

    def __init__(self, client: TripletexClient):
        self.client = client
        self.anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.files = []
        self._context_cache = {}

    def _analyze_task(self, prompt: str, has_files: bool = False) -> tuple[list[str], str]:
        """Analyze task to determine required tool categories and context."""
        prompt_lower = prompt.lower()

        matched_categories = set()
        matched_context = []

        # Always include context tools
        matched_categories.add("context")

        # ALWAYS include file tools when files are attached
        if has_files:
            matched_categories.add("file")
            matched_categories.add("voucher")  # Files often need voucher processing
            logger.info("Files attached - auto-including file and voucher tools")

        # Match categories based on keywords
        for cat_name, cat_info in TOOL_CATEGORIES.items():
            for keyword in cat_info["keywords"]:
                if keyword in prompt_lower:
                    matched_categories.add(cat_name)
                    break

        # Determine task-specific context
        if any(kw in prompt_lower for kw in ["leverandørfaktura", "supplier invoice", "incoming invoice", "inngående mva"]):
            matched_context.append("supplier_invoice")
            matched_categories.add("supplier_invoice")

        if any(kw in prompt_lower for kw in ["salary", "lønn", "payroll", "gehalt", "salario", "salário"]):
            matched_context.append("salary")
            matched_categories.add("salary")
            # Salary tasks should use voucher method - it's more reliable
            matched_categories.add("voucher")

        if any(kw in prompt_lower for kw in ["project", "prosjekt", "timer", "hours", "timesheet"]) and \
           any(kw in prompt_lower for kw in ["invoice", "faktura", "rechnung", "factura"]):
            matched_context.append("project_invoice")

        # Invoice tasks (create/send invoice to customer)
        if any(kw in prompt_lower for kw in ["factura", "faktura", "invoice", "rechnung", "facture"]) and \
           any(kw in prompt_lower for kw in ["crea", "create", "opprett", "erstellen", "créer", "send", "envía", "envoyer", "senden"]):
            matched_context.append("invoice")

        # Late fee / Purregebyr / Frais de rappel tasks
        if any(kw in prompt_lower for kw in ["late fee", "purregebyr", "frais de rappel", "reminder fee", "rappel",
                                              "overdue", "forfalt", "en retard", "überfällig", "vencida", "atrasada",
                                              "creances clients", "kundefordringer", "1500", "3400"]):
            matched_context.append("late_fee")
            matched_categories.add("order_invoice")
            matched_categories.add("voucher")
            logger.info("Late fee task detected - added late_fee context")

        if any(kw in prompt_lower for kw in ["voucher", "bilag", "bokfør", "posting", "konto", "account", "expense", "cost", "utgift", "kostnad"]):
            matched_context.append("voucher")

        # Ledger correction tasks (finding and fixing errors in vouchers)
        if any(kw in prompt_lower for kw in ["erros", "errors", "feil", "fehler", "erreurs", "errores",
                                              "corrija", "correct", "korriger", "korrigera", "corrigir",
                                              "livro razão", "ledger", "hovedbok", "reskontro",
                                              "falta", "missing", "manglende", "fehlt",
                                              "iva em falta", "mva mangler", "fehlende mwst", "iva faltante",
                                              "wrong account", "feil konto", "falsches konto", "cuenta incorrecta",
                                              "duplicate", "duplikat", "duplicado", "doublon",
                                              "reversera", "reverser", "stornera", "reverserer",
                                              "berichtigen", "rectificar", "rettelse", "correção"]):
            matched_context.append("correction")
            matched_categories.add("voucher")

        # File-based tasks usually need voucher context for invoice/receipt processing
        if has_files and "voucher" not in matched_context:
            matched_context.append("voucher")

        if any(kw in prompt_lower for kw in ["dimension", "dimensjon"]):
            matched_context.append("dimension")
            matched_categories.add("dimension")

        if any(kw in prompt_lower for kw in ["employee", "ansatt", "mitarbeiter", "admin", "kontoadministrator", "empleado", "empregado", "employé", "funcionário"]):
            matched_context.append("employee")
            matched_categories.add("employee")

        if any(kw in prompt_lower for kw in ["travel", "reise", "tagegeld", "per diem", "diem", "dietas", "mileage", "km"]):
            matched_context.append("travel")
            matched_categories.add("travel")

        if any(kw in prompt_lower for kw in ["bank", "reconciliation", "avstemming", "payment", "betaling", "pago", "zahlung", "paiement"]):
            matched_context.append("bank_reconciliation")

        if any(kw in prompt_lower for kw in ["depreciation", "avskrivning", "amortissement", "abschreibung", "depreciación", "amortização",
                                              "year-end", "årsavslutning", "årsoppgjør", "clôture", "jahresabschluss", "cierre anual",
                                              "tax provision", "skatteavsetning", "provision d'impôt", "steuerrückstellung",
                                              "prepaid", "forskuddsbetalt", "charges constatées", "immobilisations", "fixed asset",
                                              "anleggsmidler", "linéaire", "linear"]):
            matched_context.append("year_end")
            matched_categories.add("year_end")

        # Currency exchange / agio tasks
        if any(kw in prompt_lower for kw in ["agio", "valutadifferanse", "valutagevinst", "valutatap", "kurs", "kursen", "exchange rate",
                                              "eur", "usd", "gbp", "währung", "devise", "divisa", "moeda"]) and \
           any(kw in prompt_lower for kw in ["betalt", "payment", "paid", "zahlung", "paiement", "pago", "pagamento"]):
            matched_context.append("currency_agio")
            matched_categories.add("order_invoice")
            matched_categories.add("voucher")

        # ANALYSIS TASKS - comparing expenses between periods, finding biggest changes
        if any(kw in prompt_lower for kw in ["analyze", "analys", "analysis", "analyse", "analysiere", "analizar", "analisar",
                                              "compare", "comparing", "sammenlign", "vergleich", "comparer", "comparar",
                                              "increase", "økning", "aumento", "augmentation", "zunahme", "incremento",
                                              "decrease", "nedgang", "redução", "diminution", "abnahme", "disminución",
                                              "biggest", "largest", "top", "største", "maior", "größte", "plus grand", "mayor",
                                              "change", "endring", "mudança", "changement", "änderung", "cambio",
                                              "period", "periode", "período", "zeitraum"]):
            matched_context.append("analysis")
            matched_categories.add("voucher")
            logger.info("Analysis task detected - added analysis context with analyze_expense_changes guidance")

        # Build context string
        context_parts = [TASK_CONTEXT.get(ctx, "") for ctx in matched_context]
        task_context = "\n".join(context_parts)

        # Collect tools from matched categories
        tool_names = set()
        for cat_name in matched_categories:
            if cat_name in TOOL_CATEGORIES:
                tool_names.update(TOOL_CATEGORIES[cat_name]["tools"])

        # Always include api_request as fallback
        tool_names.add("api_request")

        logger.info(f"Task analysis: categories={matched_categories}, tools={len(tool_names)}")

        return list(tool_names), task_context

    def _build_tools(self, tool_names: list[str]) -> list[dict]:
        """Build tool definitions for selected tools only."""
        tools = []
        for name in tool_names:
            if name in TOOL_SCHEMAS:
                tools.append({
                    "type": "function",
                    "function": TOOL_SCHEMAS[name]
                })
        return tools

    async def execute_task(self, prompt: str, files: list[dict] = None):
        """Execute task with optimized context."""
        self.files = files or []

        # Log the task prompt for debugging
        logger.info(f"=== NEW TASK ===")
        logger.info(f"PROMPT: {prompt}")
        if self.files:
            logger.info(f"FILES: {[f['name'] for f in self.files]}")

        # PRE-EXTRACT FILE CONTENT - Don't rely on LLM to call extract_file_text!
        # This is CRITICAL - the LLM was skipping file extraction and guessing values
        extracted_content = ""
        if self.files:
            for f in self.files:
                extraction_result = self._extract_file(f["name"])
                if "text" in extraction_result:
                    file_text = extraction_result["text"]
                    extracted_content += f"\n\n=== FILE: {f['name']} ===\n{file_text[:5000]}"
                    logger.info(f"Pre-extracted {f['name']}: {len(file_text)} chars")
                else:
                    logger.warning(f"Failed to extract {f['name']}: {extraction_result}")

        # CRITICAL: Extract account numbers from BOTH prompt AND file content
        import re
        all_text = prompt + " " + extracted_content
        # Match patterns like "konto 4300", "conta 7300", "account 6020", "Konto 5000"
        account_patterns = re.findall(r'(?:konto|conta|account|Konto|conto|compte|konto\s*nr|kontonummer)\s*[:\s]*(\d{4})', all_text, re.IGNORECASE)
        # Also match account numbers in specific contexts like "til konto 6020" or "fra konto 1700"
        account_patterns += re.findall(r'(?:til|fra|to|from|auf|à|para|desde)\s+(?:konto|conta|account)\s*(\d{4})', all_text, re.IGNORECASE)
        # Match standalone "konto XXXX" or "account XXXX" patterns
        account_patterns += re.findall(r'\b(?:konto|conta|account)\s+(\d{4})\b', all_text, re.IGNORECASE)
        # Remove duplicates and sort
        extracted_accounts = sorted(set(account_patterns))
        if extracted_accounts:
            logger.info(f"EXTRACTED ACCOUNT NUMBERS FROM PROMPT/FILES: {extracted_accounts}")

        # Analyze task and get required tools (pass has_files to auto-include file tools)
        tool_names, task_context = self._analyze_task(prompt, has_files=bool(self.files))
        tools = self._build_tools(tool_names)

        # Build optimized system prompt with dynamic date
        from datetime import date
        today = date.today().isoformat()
        system_prompt = BASE_SYSTEM_PROMPT_TEMPLATE.format(today=today) + task_context

        logger.info(f"Tools: {len(tools)}, Context: ~{len(system_prompt)} chars")

        # Build user content - include extracted file content AND account numbers DIRECTLY
        account_instruction = ""
        if extracted_accounts:
            account_list = ", ".join(extracted_accounts)
            account_instruction = f"""
⚠️ MANDATORY ACCOUNT NUMBERS FROM PROMPT/FILE: {account_list}
YOU MUST USE THESE EXACT ACCOUNTS - DO NOT USE OTHER ACCOUNTS!
Call list_accounts(number="XXXX") for each account number above to get the IDs.
"""

        if extracted_content or extracted_accounts:
            user_content = f"""TASK: {prompt}
{account_instruction}
=== EXTRACTED FILE CONTENT (USE THESE EXACT VALUES!) ==={extracted_content}
=== END FILE CONTENT ===

CRITICAL INSTRUCTIONS:
1. The prompt/file specifies EXACT account numbers ({', '.join(extracted_accounts) if extracted_accounts else 'see text'}) - USE THEM!
2. Call list_accounts(number="XXXX") for EACH account number mentioned to get the account IDs
3. DO NOT guess or substitute accounts - use the EXACT numbers from the prompt!
4. Start working IMMEDIATELY - the file content is already extracted above!"""
        else:
            user_content = prompt

        # Anthropic format: messages array (no system role), system is separate
        messages = [
            {"role": "user", "content": user_content}
        ]

        # Convert tools to Anthropic format
        anthropic_tools = []
        for tool in tools:
            anthropic_tools.append({
                "name": tool["function"]["name"],
                "description": tool["function"].get("description", ""),
                "input_schema": tool["function"].get("parameters", {"type": "object", "properties": {}})
            })

        max_iterations = 15  # Bank reconciliation needs more iterations for multiple entries
        for i in range(max_iterations):
            logger.info(f"Iteration {i+1}/{max_iterations}")

            response = self.anthropic.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                system=system_prompt,
                messages=messages,
                tools=anthropic_tools if anthropic_tools else None,
            )

            # Check for tool use in response
            tool_use_blocks = [block for block in response.content if block.type == "tool_use"]

            if not tool_use_blocks:
                logger.info("Task complete - no more tool calls")
                break

            # Add assistant message with full content
            messages.append({"role": "assistant", "content": response.content})

            # Process each tool call
            tool_results = []
            for tool_use in tool_use_blocks:
                name = tool_use.name
                args = tool_use.input if tool_use.input else {}

                logger.info(f"Tool: {name}, args: {json.dumps(args)[:500]}")

                try:
                    result = await self._execute_tool(name, args)
                    result_str = json.dumps(result, default=str)[:5000]
                    logger.info(f"Tool result: {result_str[:500]}...")
                except Exception as e:
                    logger.error(f"Tool error: {e}", exc_info=True)
                    result_str = f"Error: {str(e)}"

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": result_str
                })

            # Add tool results as user message
            messages.append({"role": "user", "content": tool_results})

    async def _execute_tool(self, name: str, arguments: dict) -> Any:
        """Execute a tool by name."""

        # Ensure context is loaded for tools that need it (VAT account ID, bank account ID)
        if name in ["create_voucher", "list_vat_types", "list_accounts"] and not self._context_cache.get("vat_account_id"):
            await self._ensure_account_cache()

        # Context
        if name == "get_context":
            return await self._get_context()

        # File extraction (PDF, CSV, text)
        if name == "extract_file_text":
            return self._extract_file(arguments.get("filename", ""))

        # Employee
        if name == "list_employees":
            return await self.client.list_employees(**arguments)
        if name == "create_employee":
            # Auto-fix userType - must be valid string, not 0 or empty
            if not arguments.get("userType") or arguments.get("userType") in [0, "0", ""]:
                arguments["userType"] = "NO_ACCESS"  # Default to no system access
            # Log the exact values being used for debugging
            logger.info(f"=== CREATE EMPLOYEE VALUES ===")
            logger.info(f"  firstName: {arguments.get('firstName')}")
            logger.info(f"  lastName: {arguments.get('lastName')}")
            logger.info(f"  email: {arguments.get('email')}")
            logger.info(f"  userType: {arguments.get('userType')}")
            logger.info(f"  dateOfBirth: {arguments.get('dateOfBirth')}")
            logger.info(f"==============================")
            return await self.client.create_employee(arguments)
        if name == "create_employment":
            # Strip ALL invalid fields - employment only takes employee + startDate
            # CRITICAL: All these fields belong to employment/details, not to basic employment creation
            invalid_fields = ["employedPercentage", "employmentType", "percentOfFullTimeEquivalent",
                            "percentageOfFullTimeEquivalent", "remunerationType", "salary",
                            "annualSalary", "monthlyWage", "hourlyWage", "workingHoursScheme",
                            "employmentDetails", "hoursPerWeek", "percentageFullTime",
                            "jobTitle", "division", "employmentEndReason", "endDate", "endReason",
                            "occupationCode", "maritimeEmployment", "annualSalaryAmount",
                            "monthlyWageAmount", "hourlyWageAmount", "date"]
            for field in invalid_fields:
                if field in arguments:
                    logger.info(f"create_employment: stripping invalid field '{field}'")
                    arguments.pop(field)

            # API requires employee.dateOfBirth - fetch employee to get it
            employee_ref = arguments.get("employee", {})
            employee_id = employee_ref.get("id") if isinstance(employee_ref, dict) else employee_ref
            if employee_id:
                try:
                    emp_data = await self.client.get_employee(int(employee_id))
                    emp = emp_data.get("value", {})
                    dob = emp.get("dateOfBirth")
                    # Use default if dateOfBirth is None or empty
                    if not dob:
                        dob = "1990-01-01"
                    arguments["employee"] = {"id": int(employee_id), "dateOfBirth": dob}
                    logger.info(f"Employment: added employee dateOfBirth={dob}")
                except Exception as e:
                    logger.warning(f"Could not fetch employee {employee_id}: {e}")
                    # Use default dateOfBirth if fetch fails
                    arguments["employee"] = {"id": int(employee_id), "dateOfBirth": "1990-01-01"}

            return await self.client.create_employment(arguments)
        if name == "list_employments":
            return await self.client.list_employments(**arguments)
        if name == "create_employment_details":
            # Create employment details (salary, work schedule, etc.)
            # Auto-fix field names and remove invalid fields
            # CRITICAL: Remove employmentType - API doesn't accept it in details creation
            if "employmentType" in arguments:
                logger.info(f"create_employment_details: removing employmentType (not supported)")
                del arguments["employmentType"]
            # Fix salary field names - API uses annualSalary NOT annualSalaryAmount!
            if "annualSalaryAmount" in arguments:
                arguments["annualSalary"] = arguments.pop("annualSalaryAmount")
            # API uses hourlyWage NOT hourlyWageAmount
            if "hourlyWageAmount" in arguments:
                arguments["hourlyWage"] = arguments.pop("hourlyWageAmount")
            # monthlyWage doesn't exist in API, convert to annualSalary
            if "monthlyWageAmount" in arguments:
                monthly = arguments.pop("monthlyWageAmount")
                if "annualSalary" not in arguments:
                    arguments["annualSalary"] = monthly * 12
            if "monthlyWage" in arguments:
                monthly = arguments.pop("monthlyWage")
                if "annualSalary" not in arguments:
                    arguments["annualSalary"] = monthly * 12
            # Fix percentage field name
            if "percentOfFullTimeEquivalent" in arguments:
                arguments["percentageOfFullTimeEquivalent"] = arguments.pop("percentOfFullTimeEquivalent")
            # Fix remunerationType to valid enum
            if "remunerationType" in arguments:
                rt = arguments["remunerationType"]
                rt_lower = str(rt).lower() if rt else ""
                if "month" in rt_lower or "annual" in rt_lower or "års" in rt_lower or "year" in rt_lower:
                    arguments["remunerationType"] = "MONTHLY_WAGE"
                elif "hour" in rt_lower or "time" in rt_lower:
                    arguments["remunerationType"] = "HOURLY_WAGE"
                elif rt not in ["MONTHLY_WAGE", "HOURLY_WAGE", "COMMISION_PERCENTAGE", "FEE", "PIECEWORK_WAGE"]:
                    arguments["remunerationType"] = "MONTHLY_WAGE"
            # Fix workingHoursScheme to valid enum
            if "workingHoursScheme" in arguments:
                whs = arguments["workingHoursScheme"]
                whs_lower = str(whs).lower() if whs else ""
                if "standard" in whs_lower or "normal" in whs_lower or "not" in whs_lower:
                    arguments["workingHoursScheme"] = "NOT_SHIFT"
                elif whs not in ["NOT_SHIFT", "ROUND_THE_CLOCK", "SHIFT_365", "OFFSHORE_336", "CONTINUOUS", "OTHER_SHIFT"]:
                    arguments["workingHoursScheme"] = "NOT_SHIFT"
            # Remove invalid object references (id=0)
            if "maritimeEmployment" in arguments:
                me = arguments["maritimeEmployment"]
                if isinstance(me, dict) and me.get("id") == 0:
                    del arguments["maritimeEmployment"]
            if "occupationCode" in arguments:
                oc = arguments["occupationCode"]
                if isinstance(oc, dict) and oc.get("id") == 0:
                    del arguments["occupationCode"]
            logger.info(f"create_employment_details (fixed): {arguments}")
            return await self.client.create_employment_details(arguments)
        if name == "update_employee":
            return await self.client.update_employee(arguments["employee_id"], arguments["data"])

        # Customer
        if name == "list_customers":
            return await self.client.list_customers(**arguments)
        if name == "create_customer":
            # CRITICAL: Must set isCustomer=True for customer creation
            arguments["isCustomer"] = True

            # Handle email fields - Tripletex has both 'email' and 'invoiceEmail'
            # If only invoiceEmail specified, copy to email (main contact)
            if arguments.get("invoiceEmail") and not arguments.get("email"):
                arguments["email"] = arguments["invoiceEmail"]

            # Normalize phone number - handles various formats including international
            if "phoneNumber" in arguments and arguments["phoneNumber"]:
                phone = str(arguments["phoneNumber"]).replace(" ", "").replace("-", "").replace("(", "").replace(")", "").replace(".", "")
                # Handle various international formats
                if phone.startswith("00"):
                    phone = "+" + phone[2:]
                elif not phone.startswith("+"):
                    # Check if it looks like a full number with country code embedded
                    if len(phone) >= 10 and phone.startswith("47"):
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("34"):  # Spain
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("49"):  # Germany
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("33"):  # France
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("351"):  # Portugal
                        phone = "+" + phone
                    elif len(phone) == 8:  # Norwegian 8-digit number
                        phone = "+47" + phone
                arguments["phoneNumber"] = phone

            # Normalize organization number - remove spaces, dashes, dots
            if "organizationNumber" in arguments and arguments["organizationNumber"]:
                org_num = str(arguments["organizationNumber"]).replace(" ", "").replace("-", "").replace(".", "")
                arguments["organizationNumber"] = org_num

            # Ensure postalAddress has correct structure if provided
            if "postalAddress" in arguments and isinstance(arguments["postalAddress"], dict):
                addr = arguments["postalAddress"]
                # Normalize postalCode - remove spaces
                if "postalCode" in addr and addr["postalCode"]:
                    addr["postalCode"] = str(addr["postalCode"]).replace(" ", "")

            logger.info(f"=== CREATE CUSTOMER VALUES ===")
            logger.info(f"  name: {arguments.get('name')}")
            logger.info(f"  email: {arguments.get('email')}")
            logger.info(f"  invoiceEmail: {arguments.get('invoiceEmail')}")
            logger.info(f"  phoneNumber: {arguments.get('phoneNumber')}")
            logger.info(f"  organizationNumber: {arguments.get('organizationNumber')}")
            logger.info(f"  postalAddress: {arguments.get('postalAddress')}")
            logger.info(f"  isCustomer: {arguments.get('isCustomer')}")
            logger.info(f"==============================")
            return await self.client.create_customer(arguments)
        if name == "update_customer":
            return await self.client.update_customer(arguments["customer_id"], arguments["data"])

        # Supplier
        if name == "list_suppliers":
            result = await self.client.list_suppliers(**arguments)
            logger.info(f"Suppliers found: {len(result.get('values', []))} for query {arguments}")
            return result
        if name == "create_supplier":
            # CRITICAL: Must set isSupplier=True for supplier creation
            arguments["isSupplier"] = True

            # Handle email fields - Tripletex has both 'email' and 'invoiceEmail'
            # If only invoiceEmail specified, copy to email (main contact)
            if arguments.get("invoiceEmail") and not arguments.get("email"):
                arguments["email"] = arguments["invoiceEmail"]

            # Normalize phone number - handles various formats including international
            if "phoneNumber" in arguments and arguments["phoneNumber"]:
                phone = str(arguments["phoneNumber"]).replace(" ", "").replace("-", "").replace("(", "").replace(")", "").replace(".", "")
                # Handle various international formats
                if phone.startswith("00"):
                    phone = "+" + phone[2:]
                elif not phone.startswith("+"):
                    # Check if it looks like a full number with country code embedded
                    if len(phone) >= 10 and phone.startswith("47"):
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("34"):  # Spain
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("49"):  # Germany
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("33"):  # France
                        phone = "+" + phone
                    elif len(phone) >= 10 and phone.startswith("351"):  # Portugal
                        phone = "+" + phone
                    elif len(phone) == 8:  # Norwegian 8-digit number
                        phone = "+47" + phone
                arguments["phoneNumber"] = phone

            # Normalize organization number - remove spaces, dashes, dots
            if "organizationNumber" in arguments and arguments["organizationNumber"]:
                org_num = str(arguments["organizationNumber"]).replace(" ", "").replace("-", "").replace(".", "")
                arguments["organizationNumber"] = org_num

            # Ensure postalAddress has correct structure if provided
            if "postalAddress" in arguments and isinstance(arguments["postalAddress"], dict):
                addr = arguments["postalAddress"]
                # Normalize postalCode - remove spaces
                if "postalCode" in addr and addr["postalCode"]:
                    addr["postalCode"] = str(addr["postalCode"]).replace(" ", "")

            logger.info(f"=== CREATE SUPPLIER VALUES ===")
            logger.info(f"  name: {arguments.get('name')}")
            logger.info(f"  email: {arguments.get('email')}")
            logger.info(f"  invoiceEmail: {arguments.get('invoiceEmail')}")
            logger.info(f"  phoneNumber: {arguments.get('phoneNumber')}")
            logger.info(f"  organizationNumber: {arguments.get('organizationNumber')}")
            logger.info(f"  postalAddress: {arguments.get('postalAddress')}")
            logger.info(f"  isSupplier: {arguments.get('isSupplier')}")
            logger.info(f"==============================")
            return await self.client.create_supplier(arguments)
        if name == "update_supplier":
            return await self.client.update_supplier(arguments["supplier_id"], arguments["data"])

        # Product
        if name == "list_products":
            return await self.client.list_products(**arguments)
        if name == "create_product":
            # Auto-fix price consistency - if both excl and incl are provided, they must match
            # Tripletex auto-calculates one from the other, so only provide one
            excl = arguments.get("priceExcludingVatCurrency")
            incl = arguments.get("priceIncludingVatCurrency")
            if excl is not None and incl is not None:
                # Both provided - remove incl, let Tripletex calculate it from excl
                logger.info(f"Product price fix: removing incl ({incl}) to let Tripletex calculate from excl ({excl})")
                del arguments["priceIncludingVatCurrency"]
            return await self.client.create_product(arguments)
        if name == "update_product":
            return await self.client.update_product(arguments["product_id"], arguments["data"])

        # Order/Invoice
        if name == "list_orders":
            return await self.client.list_orders(**arguments)
        if name == "create_order":
            # Auto-fix: deliveryDate is required - default to orderDate
            if not arguments.get("deliveryDate"):
                arguments["deliveryDate"] = arguments.get("orderDate", "2026-03-22")

            # Auto-fix: ensure orderLines have proper structure
            if "orderLines" in arguments:
                # Get cached VAT type IDs for auto-correction
                output_vat_id = self._context_cache.get("vat_25_type_id")  # For sales
                input_vat_id = self._context_cache.get("vat_25_input_type_id")  # For purchases

                for line in arguments.get("orderLines", []):
                    # Check for suspicious VAT type IDs (special codes like TILB-x have high IDs)
                    vat_type = line.get("vatType", {})
                    if isinstance(vat_type, dict) and "id" in vat_type:
                        vat_id = vat_type["id"]

                        # CRITICAL FIX: Replace INPUT VAT with OUTPUT VAT for sales orders
                        # INPUT VAT (inngående avgift) is for purchases, OUTPUT VAT (utgående avgift) is for sales!
                        if input_vat_id and vat_id == input_vat_id:
                            logger.warning(f"WRONG VAT TYPE! Using INPUT VAT {vat_id} for sales order - replacing with OUTPUT VAT {output_vat_id}")
                            if output_vat_id:
                                line["vatType"] = {"id": output_vat_id}
                        # Special/reclaim VAT codes typically have high IDs (>100)
                        # Standard VAT codes (0%, 6%, 12%, 15%, 25%) usually have low IDs (1-50)
                        elif vat_id > 100:
                            logger.warning(f"Suspicious VAT type ID {vat_id} - might be special code!")
                            # Try to find a better 0% VAT type if this was supposed to be exempt
                            if self._context_cache.get("vat_0_type_id"):
                                logger.info(f"Replacing suspicious VAT {vat_id} with cached 0% type {self._context_cache['vat_0_type_id']}")
                                line["vatType"] = {"id": self._context_cache["vat_0_type_id"]}

                    # If no vatType specified and we have cached 0% VAT type, check if it might be needed
                    # This is conservative - only auto-apply 0% VAT if price is clearly VAT-exclusive
                    if "vatType" not in line:
                        # Default behavior: Tripletex uses 25% VAT if not specified
                        logger.info(f"Order line without vatType - Tripletex will use default 25%")

                    # Ensure product reference is proper object
                    if "product" in line and isinstance(line["product"], int):
                        line["product"] = {"id": line["product"]}

                    # Ensure count is set
                    if "count" not in line:
                        line["count"] = 1

            logger.info(f"Order data: {json.dumps(arguments)}")
            return await self.client.create_order(arguments)
        if name == "invoice_order":
            return await self.client.invoice_order(arguments["order_id"], arguments.get("invoice_date"))
        if name == "list_invoices":
            return await self.client.list_invoices(**arguments)
        if name == "get_invoice":
            return await self.client.get_invoice(arguments["invoice_id"])
        if name == "send_invoice":
            return await self.client.send_invoice(arguments["invoice_id"], arguments.get("send_type", "EMAIL"))
        if name == "list_payment_types":
            # Get payment types and identify which one is for incoming payments
            result = await self.client.list_payment_types()
            # Post-process to add helpful guidance
            incoming_payment_type_id = None
            for pt in result.get("values", []):
                # Check if this is an incoming payment type (for customer payments)
                if pt.get("isIncomingPayment"):
                    incoming_payment_type_id = pt["id"]
                    pt["_hint"] = "USE THIS FOR CUSTOMER INVOICE PAYMENTS"
                    break
            # Add hint at top level
            result["_recommended_incoming_payment_type_id"] = incoming_payment_type_id
            return result
        if name == "register_payment":
            return await self.client.register_invoice_payment(
                arguments["invoice_id"],
                arguments["paymentDate"],
                arguments["paymentAmount"],
                arguments["paymentTypeId"]
            )
        if name == "create_credit_note":
            return await self.client.create_credit_note(
                arguments["invoice_id"],
                arguments["date"],
                arguments.get("comment", ""),
                arguments.get("credit_note_email", "")
            )

        # Project
        if name == "list_projects":
            return await self.client.list_projects(**arguments)
        if name == "create_project":
            # Auto-fix: startDate is required
            if not arguments.get("startDate"):
                arguments["startDate"] = "2026-03-22"
                logger.info("Auto-set project startDate to today")

            # Ensure projectManager reference is proper object
            if "projectManager" in arguments:
                pm = arguments["projectManager"]
                if isinstance(pm, int):
                    arguments["projectManager"] = {"id": pm}

            # Ensure customer reference is proper object
            if "customer" in arguments:
                cust = arguments["customer"]
                if isinstance(cust, int):
                    arguments["customer"] = {"id": cust}

            logger.info(f"Project data: {json.dumps(arguments)}")
            return await self.client.create_project(arguments)
        if name == "update_project":
            # Strip budget field - it doesn't exist in API and causes 422 errors
            data = arguments.get("data", {})
            data.pop("budget", None)
            return await self.client.update_project(arguments["project_id"], data)
        if name == "create_timesheet_entry":
            # Ensure references are proper objects
            for field in ["project", "activity", "employee"]:
                if field in arguments:
                    val = arguments[field]
                    if isinstance(val, int):
                        arguments[field] = {"id": val}

            # Ensure hours is numeric
            if "hours" in arguments:
                arguments["hours"] = float(arguments["hours"])

            logger.info(f"Timesheet data: {json.dumps(arguments)}")
            return await self.client.create_timesheet_entry(arguments)
        if name == "list_activities":
            return await self.client.list_activities(**arguments)
        if name == "create_activity":
            # Auto-fix activityType - required, default to 1 (GENERAL)
            if not arguments.get("activityType"):
                arguments["activityType"] = 1
            logger.info(f"Activity data: {json.dumps(arguments)}")
            return await self.client.create_activity(arguments)

        # Department
        if name == "list_departments":
            return await self.client.list_departments(**arguments)
        if name == "create_department":
            return await self.client.create_department(arguments)
        if name == "update_department":
            return await self.client.update_department(arguments["department_id"], arguments["data"])

        # Voucher/Ledger
        if name == "list_accounts":
            return await self.client.list_accounts(**arguments)
        if name == "list_vat_types":
            return await self.client.list_vat_types(**arguments)
        if name == "list_postings":
            # Auto-fix: dateFrom and dateTo are required
            if "dateFrom" not in arguments:
                arguments["dateFrom"] = "2025-01-01"
            if "dateTo" not in arguments:
                arguments["dateTo"] = "2026-12-31"
            return await self.client.list_postings(**arguments)
        if name == "analyze_expense_changes":
            # Helper tool: Calculate expense changes between two periods
            return await self._analyze_expense_changes(arguments)
        if name == "create_voucher":
            # Auto-correct common voucher issues
            if "postings" in arguments:
                for posting in arguments["postings"]:
                    # CRITICAL: amountGross MUST equal amountGrossCurrency
                    if "amountGrossCurrency" in posting:
                        posting["amountGross"] = posting["amountGrossCurrency"]
                    elif "amountGross" in posting:
                        posting["amountGrossCurrency"] = posting["amountGross"]
                    # Ensure account has required fields
                    if "account" in posting and isinstance(posting["account"], dict):
                        if "id" in posting["account"] and "name" not in posting["account"]:
                            # Add placeholder name - API requires it
                            posting["account"]["name"] = "Account"

            # CRITICAL: Warn about customer/supplier ledger accounts that need entity references
            # Account 1500 (Kundefordringer/Customer receivables) requires customer:{id}
            # Account 2400 (Leverandørgjeld/Supplier payables) requires supplier:{id}
            if "postings" in arguments:
                customer_account_id = self._context_cache.get("customer_account_id")
                supplier_account_id = self._context_cache.get("supplier_account_id")
                missing_refs = []

                for posting in arguments["postings"]:
                    account_id = posting.get("account", {}).get("id")
                    if account_id:
                        # Check if posting to customer receivables without customer
                        if customer_account_id and account_id == customer_account_id and not posting.get("customer"):
                            logger.warning(f"VOUCHER ERROR: Posting to customer account {account_id} without customer reference!")
                            missing_refs.append(f"Account 1500 (Kundefordringer) requires customer:{{id: CUSTOMER_ID}} in the posting!")
                        # Check if posting to supplier payables without supplier
                        if supplier_account_id and account_id == supplier_account_id and not posting.get("supplier"):
                            logger.warning(f"VOUCHER ERROR: Posting to supplier account {account_id} without supplier reference!")
                            missing_refs.append(f"Account 2400 (Leverandørgjeld) requires supplier:{{id: SUPPLIER_ID}} in the posting!")

                # Return error with instructions if missing entity references
                if missing_refs:
                    error_msg = "VALIDATION ERROR: " + " ".join(missing_refs)
                    error_msg += " Please retry with the correct customer/supplier reference in the posting."
                    return {"error": error_msg, "hint": "Add customer:{id: X} or supplier:{id: X} to the posting that uses account 1500 or 2400"}
            # Auto-fix expense vouchers with VAT (2 postings -> 3 postings)
            # ONLY for SUPPLIER INVOICES (has supplier on credit side) - NOT for bank expenses
            if "postings" in arguments and len(arguments["postings"]) == 2:
                postings = arguments["postings"]
                supplier_posting = next((p for p in postings if p.get("supplier")), None)
                expense_posting = next((p for p in postings if p.get("amountGross", 0) > 0), None)
                contra_posting = next((p for p in postings if p.get("amountGross", 0) < 0), None)

                if expense_posting and contra_posting:
                    gross = abs(contra_posting.get("amountGross", 0))
                    expense_amt = expense_posting.get("amountGross", 0)

                    # Get account IDs for comparison
                    vat_account_id = self._context_cache.get("vat_account_id")
                    expense_account_id = expense_posting.get("account", {}).get("id")

                    # DON'T trigger if expense account is VAT account (it's a VAT correction, not an expense)
                    is_vat_correction = expense_account_id and vat_account_id and expense_account_id == vat_account_id

                    # DON'T trigger if this is a PAYMENT voucher (supplier on debit side = paying off supplier)
                    is_payment_voucher = supplier_posting and supplier_posting.get("amountGross", 0) > 0

                    # ONLY trigger for SUPPLIER INVOICES (supplier on credit side, gross amounts match)
                    # For bank/card expenses, let Tripletex handle VAT via vatType automatically
                    is_supplier_invoice = supplier_posting and supplier_posting.get("amountGross", 0) < 0

                    should_split = (
                        gross > 0 and
                        abs(expense_amt - gross) < 1 and
                        is_supplier_invoice and
                        not is_vat_correction and
                        not is_payment_voucher
                    )

                    if should_split:
                        net = round(gross / 1.25, 2)
                        vat = round(gross - net, 2)

                        # Ensure we have VAT account ID
                        vat_acct_id = self._context_cache.get("vat_account_id")
                        if not vat_acct_id:
                            # Fetch it now if not cached
                            try:
                                vat_accounts = await self.client.list_accounts(number="2710")
                                if vat_accounts.get("values"):
                                    vat_acct_id = vat_accounts["values"][0]["id"]
                                    self._context_cache["vat_account_id"] = vat_acct_id
                            except Exception as e:
                                logger.warning(f"Could not fetch VAT account: {e}")

                        if vat_acct_id:
                            # Remove vatType from expense - we'll use explicit postings for supplier invoices
                            if "vatType" in expense_posting:
                                del expense_posting["vatType"]

                            # Fix expense to net amount
                            expense_posting["amountGross"] = net
                            expense_posting["amountGrossCurrency"] = net
                            expense_posting["row"] = 1

                            # Add VAT posting (account 2710)
                            vat_posting = {
                                "account": {"id": vat_acct_id, "name": "Account"},
                                "amountGross": vat,
                                "amountGrossCurrency": vat,
                                "row": 2
                            }

                            # Keep contra posting (supplier)
                            contra_posting["row"] = 3

                            arguments["postings"] = [expense_posting, vat_posting, contra_posting]
                            logger.info(f"Auto-fixed supplier invoice VAT: gross={gross}, net={net}, vat={vat}")
                        else:
                            logger.warning("Could not auto-fix VAT - no VAT account ID available")
                    elif is_payment_voucher:
                        logger.info(f"Skipped VAT fix for payment voucher (supplier on debit side)")
                    else:
                        logger.info(f"No VAT fix needed - letting Tripletex handle via vatType")
            logger.info(f"Voucher data: {json.dumps(arguments)}")
            return await self.client.create_voucher(arguments)
        if name == "reverse_voucher":
            return await self.client.reverse_voucher(arguments["voucher_id"], arguments["date"])

        # Travel
        if name == "create_travel_expense":
            from datetime import date
            today = date.today().isoformat()

            # Auto-add travelDetails for per diem (required for perDiemCompensation to work)
            # If the prompt mentions per diem/dietas/dagpenger etc., we need travelDetails
            if not arguments.get("travelDetails"):
                # Add default travelDetails for per diem support
                arguments["travelDetails"] = {
                    "departureDate": today,
                    "returnDate": today,
                    "destination": arguments.get("title", "Travel")  # Use title as destination if available
                }
                logger.info("Auto-added travelDetails for per diem support")
            else:
                # Ensure travelDetails has required fields
                td = arguments["travelDetails"]
                if "departureDate" not in td:
                    td["departureDate"] = today
                if "returnDate" not in td:
                    td["returnDate"] = td.get("departureDate", today)
                if "destination" not in td:
                    td["destination"] = arguments.get("title", "Travel")

            # If destination is provided, use it in travelDetails
            if arguments.get("destination") and arguments["travelDetails"]["destination"] == "Travel":
                arguments["travelDetails"]["destination"] = arguments["destination"]

            return await self.client.create_travel_expense(arguments)
        if name == "create_travel_cost":
            # Ensure travelExpense reference is proper object
            if "travelExpense" in arguments:
                te = arguments["travelExpense"]
                if isinstance(te, int):
                    arguments["travelExpense"] = {"id": te}

            # Ensure cost category is proper object
            if "costCategory" in arguments:
                cc = arguments["costCategory"]
                if isinstance(cc, int):
                    arguments["costCategory"] = {"id": cc}

            # Ensure payment type is proper object
            if "paymentType" in arguments:
                pt = arguments["paymentType"]
                if isinstance(pt, int):
                    arguments["paymentType"] = {"id": pt}

            logger.info(f"Travel cost data: {json.dumps(arguments)}")
            return await self.client.create_travel_cost(arguments)
        if name == "create_mileage_allowance":
            # Ensure travelExpense reference is proper object
            if "travelExpense" in arguments:
                te = arguments["travelExpense"]
                if isinstance(te, int):
                    arguments["travelExpense"] = {"id": te}

            # Ensure km is numeric
            if "km" in arguments:
                arguments["km"] = float(arguments["km"])

            logger.info(f"Mileage data: {json.dumps(arguments)}")
            return await self.client.create_mileage_allowance(arguments)
        if name == "create_per_diem":
            # Ensure travelExpense reference is proper object
            if "travelExpense" in arguments:
                te = arguments["travelExpense"]
                if isinstance(te, int):
                    arguments["travelExpense"] = {"id": te}
                elif isinstance(te, dict) and "id" not in te:
                    logger.warning("Per diem travelExpense missing id")

            # Location is required - NEVER default to Oslo, let the LLM extract it
            if "location" not in arguments or not arguments.get("location"):
                # Try to get destination from travelExpense if available
                logger.warning("Per diem location not provided - task likely specifies destination city!")
                arguments["location"] = "Norge"  # More generic fallback than Oslo

            # Ensure count is numeric (int or float)
            if "count" in arguments:
                arguments["count"] = float(arguments["count"])

            # Ensure rate is numeric if provided
            if "rate" in arguments:
                arguments["rate"] = float(arguments["rate"])

            # overnightAccommodation field for accommodation-related per diem
            # If not specified, default based on context
            if "overnightAccommodation" not in arguments:
                # If there's a count > 1, likely needs accommodation
                if arguments.get("count", 1) > 1:
                    arguments["overnightAccommodation"] = "HOTEL"

            logger.info(f"Per diem data: {json.dumps(arguments)}")
            return await self.client.create_per_diem_compensation(arguments)
        if name == "list_cost_categories":
            return await self.client.request("GET", "/travelExpense/costCategory", params={"count": 100})
        if name == "list_travel_payment_types":
            return await self.client.request("GET", "/travelExpense/paymentType", params={"count": 50})
        if name == "deliver_travel_expense":
            return await self.client.deliver_travel_expense(arguments["id"])

        # Salary
        if name == "list_salary_types":
            return await self.client.list_salary_types()
        if name == "create_salary_transaction":
            return await self.client.request("POST", "/salary/transaction", json_data=arguments)

        # Dimensions
        if name == "create_accounting_dimension":
            return await self.client.request("POST", "/ledger/accountingDimensionName", json_data=arguments)
        if name == "create_accounting_dimension_value":
            return await self.client.request("POST", "/ledger/accountingDimensionValue", json_data=arguments)
        if name == "list_accounting_dimensions":
            return await self.client.request("GET", "/ledger/accountingDimensionName")
        if name == "list_accounting_dimension_values":
            return await self.client.request("GET", "/ledger/accountingDimensionValue", params=arguments)

        # Generic API request
        if name == "api_request":
            endpoint = arguments["endpoint"]
            # Strip /v2 prefix if LLM included it (base_url already has /v2)
            if endpoint.startswith("/v2/"):
                endpoint = endpoint[3:]  # Remove "/v2" prefix

            # Auto-fix common wrong endpoint paths
            import re
            # /employment -> /employee/employment (wrong path)
            if endpoint.startswith("/employment"):
                endpoint = "/employee" + endpoint
                logger.info(f"Fixed endpoint path: {arguments['endpoint']} -> {endpoint}")
            # /employee/{id}/employment -> /employee/employment?employeeId={id}
            emp_pattern = re.match(r"/employee/(\d+)/employment", endpoint)
            if emp_pattern:
                employee_id = emp_pattern.group(1)
                endpoint = "/employee/employment"
                params = arguments.get("params", {}) or {}
                params["employeeId"] = employee_id
                arguments["params"] = params
                logger.info(f"Fixed endpoint path: {arguments['endpoint']} -> {endpoint}?employeeId={employee_id}")

            # Block broken endpoints that waste iterations
            if "/supplierInvoice" in endpoint or "/incomingInvoice" in endpoint:
                return {"error": "BLOCKED: /supplierInvoice and /incomingInvoice don't work! Use create_voucher with 3 postings instead (expense, VAT 2710, supplier 2400)."}
            # Block project budget endpoint - doesn't exist
            if "/project/budget" in endpoint:
                return {"error": "BLOCKED: /project/budget endpoint doesn't exist! Budget cannot be set via API."}
            # CRITICAL: Block ledger/posting via api_request - use list_postings or analyze_expense_changes instead!
            if "/ledger/posting" in endpoint:
                return {"error": "BLOCKED: Use list_postings tool (NOT api_request) for ledger queries! For analysis tasks comparing periods, use analyze_expense_changes tool which is MUCH more efficient. Do NOT repeatedly query postings - take ACTION instead!"}
            # Auto-correct voucher postings
            data = arguments.get("data")
            # Strip budget from project updates - field doesn't exist and causes 422
            if "/project/" in endpoint and arguments.get("method") in ["PUT", "POST"] and data:
                data.pop("budget", None)
            if "/ledger/voucher" in endpoint and data and "postings" in data:
                for posting in data["postings"]:
                    # CRITICAL: amountGross MUST equal amountGrossCurrency
                    if "amountGrossCurrency" in posting:
                        posting["amountGross"] = posting["amountGrossCurrency"]
                    elif "amountGross" in posting:
                        posting["amountGrossCurrency"] = posting["amountGross"]
                    # Ensure account has required fields
                    if "account" in posting and isinstance(posting["account"], dict):
                        if "id" in posting["account"] and "name" not in posting["account"]:
                            posting["account"]["name"] = "Account"
            # Auto-correct employment creation - strip invalid fields and add dateOfBirth
            if endpoint.rstrip("/") == "/employee/employment" and arguments.get("method") == "POST" and data:
                # Strip ALL invalid fields that belong to employment/details, not to basic employment
                # CRITICAL: Employment endpoint ONLY accepts: employee (with dateOfBirth) + startDate
                invalid_fields = ["employedPercentage", "employmentType", "percentOfFullTimeEquivalent",
                                "percentageOfFullTimeEquivalent", "remunerationType", "salary",
                                "annualSalary", "monthlyWage", "hourlyWage", "workingHoursScheme",
                                "employmentDetails", "hoursPerWeek", "percentageFullTime",
                                "jobTitle", "division", "employmentEndReason", "endDate", "endReason",
                                "occupationCode", "maritimeEmployment", "annualSalaryAmount",
                                "monthlyWageAmount", "hourlyWageAmount", "date"]
                for field in invalid_fields:
                    if field in data:
                        logger.info(f"Stripping invalid employment field: {field}")
                        data.pop(field)
                # Ensure employee has dateOfBirth
                employee_ref = data.get("employee", {})
                employee_id = employee_ref.get("id") if isinstance(employee_ref, dict) else employee_ref
                if employee_id:
                    dob = employee_ref.get("dateOfBirth") if isinstance(employee_ref, dict) else None
                    if not dob:
                        try:
                            emp_data = await self.client.get_employee(int(employee_id))
                            emp = emp_data.get("value", {})
                            dob = emp.get("dateOfBirth")
                            if not dob:
                                dob = "1990-01-01"
                        except Exception as e:
                            logger.warning(f"Could not fetch employee {employee_id}: {e}")
                            dob = "1990-01-01"
                    data["employee"] = {"id": int(employee_id), "dateOfBirth": dob}
                    logger.info(f"API employment: set employee dateOfBirth={dob}")

            # Auto-correct employment details field names and types
            if "/employment/details" in endpoint and data:
                # CRITICAL: employmentType is NOT supported by the API for POST - remove it entirely
                if "employmentType" in data:
                    logger.info(f"Removing employmentType from employment/details (not supported)")
                    del data["employmentType"]

                if "percentOfFullTimeEquivalent" in data:
                    data["percentageOfFullTimeEquivalent"] = data.pop("percentOfFullTimeEquivalent")
                # Fix remunerationType - must be string enum
                # Valid: MONTHLY_WAGE, HOURLY_WAGE, COMMISION_PERCENTAGE, FEE, PIECEWORK_WAGE
                if "remunerationType" in data:
                    rt = data["remunerationType"]
                    rt_lower = str(rt).lower() if rt else ""
                    logger.info(f"Employment details remunerationType before fix: {rt}")
                    # Convert common wrong values to correct strings
                    if rt in [1, "1"] or "month" in rt_lower or "fast" in rt_lower or "fixed" in rt_lower or "annual" in rt_lower or "års" in rt_lower or "year" in rt_lower:
                        data["remunerationType"] = "MONTHLY_WAGE"
                    elif rt in [2, "2"] or "hour" in rt_lower or "time" in rt_lower:
                        data["remunerationType"] = "HOURLY_WAGE"
                    elif "commission" in rt_lower or "prosent" in rt_lower or "percent" in rt_lower:
                        data["remunerationType"] = "COMMISION_PERCENTAGE"
                    elif "fee" in rt_lower or "honorar" in rt_lower:
                        data["remunerationType"] = "FEE"
                    elif "piece" in rt_lower or "akkord" in rt_lower:
                        data["remunerationType"] = "PIECEWORK_WAGE"
                    elif rt not in ["MONTHLY_WAGE", "HOURLY_WAGE", "COMMISION_PERCENTAGE", "FEE", "PIECEWORK_WAGE"]:
                        # Default to monthly if unrecognized
                        data["remunerationType"] = "MONTHLY_WAGE"
                    logger.info(f"Employment details remunerationType after fix: {data['remunerationType']}")
                # Fix wage field names - API uses annualSalary NOT annualSalaryAmount!
                if "annualSalaryAmount" in data:
                    data["annualSalary"] = data.pop("annualSalaryAmount")
                if "hourlyWageAmount" in data:
                    data["hourlyWage"] = data.pop("hourlyWageAmount")
                # monthlyWage/monthlyWageAmount doesn't exist in API, convert to annualSalary
                if "monthlyWageAmount" in data:
                    monthly = data.pop("monthlyWageAmount")
                    if "annualSalary" not in data:
                        data["annualSalary"] = monthly * 12
                if "monthlyWage" in data:
                    monthly = data.pop("monthlyWage")
                    if "annualSalary" not in data:
                        data["annualSalary"] = monthly * 12
                # Also strip maritimeEmployment if it has id=0 (invalid reference)
                if "maritimeEmployment" in data:
                    me = data["maritimeEmployment"]
                    if isinstance(me, dict) and me.get("id") == 0:
                        del data["maritimeEmployment"]
                # Also strip occupationCode if it has id=0 (invalid reference)
                if "occupationCode" in data:
                    oc = data["occupationCode"]
                    if isinstance(oc, dict) and oc.get("id") == 0:
                        del data["occupationCode"]
                # Fix workingHoursScheme - must be string enum
                # Valid: NOT_SHIFT, ROUND_THE_CLOCK, SHIFT_365, OFFSHORE_336, CONTINUOUS, OTHER_SHIFT
                if "workingHoursScheme" in data:
                    whs = data["workingHoursScheme"]
                    whs_lower = str(whs).lower() if whs else ""
                    logger.info(f"Employment details workingHoursScheme before fix: {whs}")
                    # Convert to valid enum values
                    if whs in [1, "1"] or "standard" in whs_lower or "normal" in whs_lower or "not" in whs_lower or "regular" in whs_lower:
                        data["workingHoursScheme"] = "NOT_SHIFT"
                    elif "round" in whs_lower or "clock" in whs_lower or "24" in whs_lower:
                        data["workingHoursScheme"] = "ROUND_THE_CLOCK"
                    elif "365" in whs_lower:
                        data["workingHoursScheme"] = "SHIFT_365"
                    elif "offshore" in whs_lower or "336" in whs_lower:
                        data["workingHoursScheme"] = "OFFSHORE_336"
                    elif "continuous" in whs_lower or "kontinu" in whs_lower:
                        data["workingHoursScheme"] = "CONTINUOUS"
                    elif "shift" in whs_lower or "skift" in whs_lower:
                        data["workingHoursScheme"] = "OTHER_SHIFT"
                    elif whs not in ["NOT_SHIFT", "ROUND_THE_CLOCK", "SHIFT_365", "OFFSHORE_336", "CONTINUOUS", "OTHER_SHIFT"]:
                        # Default to standard working hours
                        data["workingHoursScheme"] = "NOT_SHIFT"
                    logger.info(f"Employment details workingHoursScheme after fix: {data['workingHoursScheme']}")
            # Auto-fix activity creation - activityType required
            if "/activity" in endpoint and arguments.get("method") == "POST" and data:
                if not data.get("activityType"):
                    data["activityType"] = 1  # Default to GENERAL
            # Auto-fix employee creation - userType required (but NOT for employment/details)
            if endpoint.rstrip("/") == "/employee" and arguments.get("method") == "POST" and data:
                if not data.get("userType") or data.get("userType") in [0, "0", ""]:
                    data["userType"] = "NO_ACCESS"  # Default to no system access
                    logger.info(f"Auto-fixed employee userType to NO_ACCESS")
            return await self.client.request(
                arguments["method"],
                endpoint,
                params=arguments.get("params"),
                json_data=data
            )

        return {"error": f"Unknown tool: {name}"}

    async def _ensure_account_cache(self):
        """Ensure common account IDs are cached before voucher operations."""
        if self._context_cache.get("vat_account_id"):
            return  # Already cached

        logger.info("Pre-caching account IDs for voucher operations...")

        # Cache VAT account (2710)
        try:
            vat_accounts = await self.client.list_accounts(number="2710")
            if vat_accounts.get("values"):
                self._context_cache["vat_account_id"] = vat_accounts["values"][0]["id"]
                logger.info(f"Cached VAT account 2710 ID: {self._context_cache['vat_account_id']}")
        except Exception as e:
            logger.warning(f"Could not cache VAT account: {e}")

        # Cache bank account (1920)
        try:
            bank_accounts = await self.client.list_accounts(number="1920")
            if bank_accounts.get("values"):
                self._context_cache["bank_account_id"] = bank_accounts["values"][0]["id"]
                logger.info(f"Cached bank account 1920 ID: {self._context_cache['bank_account_id']}")
        except Exception as e:
            logger.warning(f"Could not cache bank account: {e}")

        # Cache customer receivables account (1500) - postings here need customer:{id}
        try:
            cust_accounts = await self.client.list_accounts(number="1500")
            if cust_accounts.get("values"):
                self._context_cache["customer_account_id"] = cust_accounts["values"][0]["id"]
                logger.info(f"Cached customer account 1500 ID: {self._context_cache['customer_account_id']}")
        except Exception as e:
            logger.warning(f"Could not cache customer account: {e}")

        # Cache supplier account (2400)
        try:
            supplier_accounts = await self.client.list_accounts(number="2400")
            if supplier_accounts.get("values"):
                self._context_cache["supplier_account_id"] = supplier_accounts["values"][0]["id"]
                logger.info(f"Cached supplier account 2400 ID: {self._context_cache['supplier_account_id']}")
        except Exception as e:
            logger.warning(f"Could not cache supplier account: {e}")

        # Cache VAT types
        try:
            vat_types = await self.client.list_vat_types()
            # First pass: collect all VAT types by percentage
            # CRITICAL: Separate OUTPUT VAT (for sales) from INPUT VAT (for purchases)
            vat_25_output_candidates = []  # For sales orders/invoices
            vat_25_input_candidates = []   # For purchase vouchers
            vat_0_candidates = []

            for vt in vat_types.get("values", []):
                vt_id = vt.get("id")
                # Skip ID 0 - it's a parent/grouping type, not usable in transactions
                if vt_id is None or vt_id == 0:
                    continue

                vt_name = vt.get("name", "").lower()
                vt_code = vt.get("code", "").lower() if vt.get("code") else ""

                # TILB codes are special reclaim codes that cause errors in orders
                is_tilb = "tilb" in vt_name or "tilbakeføring" in vt_name or "tilb" in vt_code

                if vt.get("percentage") == 25 and not is_tilb:
                    # Distinguish between OUTPUT VAT (utgående) and INPUT VAT (inngående)
                    # OUTPUT VAT is for SALES, INPUT VAT is for PURCHASES
                    is_output = "utgående" in vt_name or "outgoing" in vt_name or "output" in vt_name
                    is_input = "inngående" in vt_name or "incoming" in vt_name or "input" in vt_name or "fradrag" in vt_name

                    if is_output:
                        vat_25_output_candidates.append((vt_id, vt_name, vt_code))
                    elif is_input:
                        vat_25_input_candidates.append((vt_id, vt_name, vt_code))
                    else:
                        # Unknown type - assume output VAT (more common use case)
                        vat_25_output_candidates.append((vt_id, vt_name, vt_code))
                elif vt.get("percentage") == 0 and not is_tilb:
                    vat_0_candidates.append((vt_id, vt_name, vt_code))

            # Select best 25% OUTPUT VAT type for SALES (prefer low IDs < 100)
            for vt_id, vt_name, vt_code in sorted(vat_25_output_candidates, key=lambda x: x[0]):
                if vt_id < 100:
                    self._context_cache["vat_25_type_id"] = vt_id
                    logger.info(f"Selected 25% OUTPUT VAT type: {vt_id} ({vt_name})")
                    break

            # Fallback: if no output VAT found, use any 25% non-input VAT
            if not self._context_cache.get("vat_25_type_id") and vat_25_output_candidates:
                self._context_cache["vat_25_type_id"] = vat_25_output_candidates[0][0]
                logger.info(f"Fallback 25% VAT type: {vat_25_output_candidates[0]}")

            # Select best 25% INPUT VAT type for PURCHASES (supplier invoices)
            for vt_id, vt_name, vt_code in sorted(vat_25_input_candidates, key=lambda x: x[0]):
                if vt_id < 100:
                    self._context_cache["vat_25_input_type_id"] = vt_id
                    logger.info(f"Selected 25% INPUT VAT type: {vt_id} ({vt_name})")
                    break

            # Select best 0% VAT type for EXEMPT transactions
            # Priority: types with standard exempt keywords and low IDs
            standard_0_keywords = ["avgiftsfri", "fritatt", "exempt", "null", "ingen", "utenom",
                                   "utenfor", "exempt", "zero", "0%", "eksport", "export",
                                   "fritak", "unntatt", "innenlands"]

            best_0_type = None
            best_0_score = -1

            for vt_id, vt_name, vt_code in vat_0_candidates:
                score = 0
                # Check if name contains standard exempt keywords
                for kw in standard_0_keywords:
                    if kw in vt_name:
                        score += 10
                # Prefer low IDs (more likely to be standard codes)
                if vt_id < 50:
                    score += 5
                elif vt_id < 100:
                    score += 2
                # Prefer IDs that look like standard sequential codes
                if 1 <= vt_id <= 20:
                    score += 3

                if score > best_0_score or (score == best_0_score and vt_id < (best_0_type or 999)):
                    best_0_score = score
                    best_0_type = vt_id

            if best_0_type:
                self._context_cache["vat_0_type_id"] = best_0_type
            elif vat_0_candidates:
                # Fallback: just pick the lowest ID that's not 0
                self._context_cache["vat_0_type_id"] = min(vt[0] for vt in vat_0_candidates)

            logger.info(f"Cached VAT types: 25% OUTPUT={self._context_cache.get('vat_25_type_id')}, 25% INPUT={self._context_cache.get('vat_25_input_type_id')}, 0%={self._context_cache.get('vat_0_type_id')}")
            logger.info(f"VAT 0% candidates: {vat_0_candidates[:5]}")
        except Exception as e:
            logger.warning(f"Could not cache VAT types: {e}")

        # Cache incoming payment type ID for customer invoice payments
        try:
            payment_types = await self.client.list_payment_types()
            for pt in payment_types.get("values", []):
                if pt.get("isIncomingPayment"):
                    self._context_cache["incoming_payment_type_id"] = pt["id"]
                    logger.info(f"Cached incoming payment type ID: {pt['id']}")
                    break
        except Exception as e:
            logger.warning(f"Could not cache payment types: {e}")

    async def _get_context(self) -> dict:
        """Get company context and ensure bank account is configured."""
        if "context" in self._context_cache:
            return self._context_cache["context"]

        who = await self.client.get_company_info()
        depts = await self.client.list_departments()

        # Try to ensure bank account is configured for invoicing
        await self._ensure_bank_account()

        # Pre-cache account IDs
        await self._ensure_account_cache()

        context = {
            "employeeId": who.get("value", {}).get("employee", {}).get("id"),
            "companyId": who.get("value", {}).get("company", {}).get("id"),
            "departments": [{"id": d["id"], "name": d["name"]} for d in depts.get("values", [])],
            "vat25TypeId": self._context_cache.get("vat_25_type_id"),  # VAT type ID for 25% OUTPUT VAT (for SALES only!)
            "vat25InputTypeId": self._context_cache.get("vat_25_input_type_id"),  # VAT type ID for 25% INPUT VAT (for EXPENSES/purchases!)
            "vat0TypeId": self._context_cache.get("vat_0_type_id"),  # VAT type ID for 0% VAT
            "incomingPaymentTypeId": self._context_cache.get("incoming_payment_type_id"),  # For customer invoice payments
            "today": "2026-03-22"
        }

        self._context_cache["context"] = context
        return context

    async def _ensure_bank_account(self):
        """Ensure company has a bank account configured for invoicing."""
        try:
            # Find bank account (1920)
            accounts = await self.client.list_accounts(number="1920")
            bank_accounts = accounts.get("values", [])

            if bank_accounts:
                account = bank_accounts[0]
                account_id = account.get("id")
                current_bank_num = account.get("bankAccountNumber")

                # Cache bank account ID for auto-correction
                self._context_cache["bank_account_id"] = account_id

                # If no bank account number, set a valid Norwegian test number
                if not current_bank_num:
                    # Valid Norwegian bank account: 9710.41.33219 (MOD11 checksum valid)
                    logger.info("Setting up bank account number for invoicing")
                    try:
                        await self.client.update_account(account_id, {
                            "id": account_id,
                            "version": account.get("version", 0),
                            "bankAccountNumber": "97104133219"
                        })
                        logger.info("Bank account number configured successfully")
                    except Exception as e:
                        logger.warning(f"Could not set bank account: {e}")
        except Exception as e:
            logger.warning(f"Bank account check failed: {e}")

    def _extract_file(self, filename: str) -> dict:
        """Extract text from file (PDF, CSV, or text). Uses OCR for image-based PDFs."""
        import os
        # Try exact match first, then basename match
        for f in self.files:
            if f["name"] == filename or os.path.basename(f["name"]) == filename or f["name"].endswith(filename):
                try:
                    name_lower = f["name"].lower()
                    content = f["content"]

                    # PDF files
                    if name_lower.endswith(".pdf"):
                        import pdfplumber
                        with pdfplumber.open(io.BytesIO(content)) as pdf:
                            text = "\n".join(p.extract_text() or "" for p in pdf.pages)

                        # If very little text extracted, try OCR
                        if len(text.strip()) < 100:
                            logger.info(f"PDF has little text ({len(text)} chars), attempting OCR...")
                            try:
                                from pdf2image import convert_from_bytes
                                import pytesseract

                                # Convert PDF to images
                                images = convert_from_bytes(content, dpi=200)
                                ocr_texts = []
                                for i, img in enumerate(images):
                                    # Use multiple languages for OCR
                                    ocr_text = pytesseract.image_to_string(img, lang='nor+eng+deu+fra+spa+por')
                                    ocr_texts.append(ocr_text)
                                    logger.info(f"OCR page {i+1}: {len(ocr_text)} chars")
                                text = "\n".join(ocr_texts)
                                logger.info(f"OCR extracted {len(text)} chars total")
                            except Exception as ocr_error:
                                logger.warning(f"OCR failed: {ocr_error}")
                                # Fall back to whatever pdfplumber got

                        logger.info(f"=== FILE CONTENT ({f['name']}) ===")
                        logger.info(f"{text[:1000]}{'...' if len(text) > 1000 else ''}")
                        return {"text": text.strip(), "filename": f["name"], "type": "pdf"}

                    # CSV/text files - decode as text
                    else:
                        # Try UTF-8 first, then latin-1
                        try:
                            text = content.decode("utf-8")
                        except UnicodeDecodeError:
                            text = content.decode("latin-1")
                        logger.info(f"=== FILE CONTENT ({f['name']}) ===")
                        logger.info(f"{text[:1000]}{'...' if len(text) > 1000 else ''}")
                        return {"text": text.strip(), "filename": f["name"], "type": "text/csv"}

                except Exception as e:
                    return {"error": str(e), "filename": f["name"]}

        available = [f["name"] for f in self.files]
        return {"error": f"File not found: {filename}", "available_files": available}

    async def _analyze_expense_changes(self, args: dict) -> dict:
        """Calculate expense account changes between two periods and return top N with biggest increases."""
        from collections import defaultdict

        period1_from = args["period1_from"]
        period1_to = args["period1_to"]
        period2_from = args["period2_from"]
        period2_to = args["period2_to"]
        top_n = args.get("top_n", 3)
        account_from = args.get("account_from", 4000)
        account_to = args.get("account_to", 8999)

        try:
            # Get period 1 postings
            result1 = await self.client.request(
                "GET", "/ledger/posting",
                params={
                    "dateFrom": period1_from,
                    "dateTo": period1_to,
                    "accountNumberFrom": account_from,
                    "accountNumberTo": account_to,
                    "count": 10000,
                    "fields": "account(id,number,name),amount"
                }
            )

            # Get period 2 postings
            result2 = await self.client.request(
                "GET", "/ledger/posting",
                params={
                    "dateFrom": period2_from,
                    "dateTo": period2_to,
                    "accountNumberFrom": account_from,
                    "accountNumberTo": account_to,
                    "count": 10000,
                    "fields": "account(id,number,name),amount"
                }
            )

            logger.info(f"Period 1 postings: {len(result1.get('values', []))}, Period 2: {len(result2.get('values', []))}")

            # Aggregate by account - track ONLY DEBITS (positive amounts = expenses)
            def aggregate_expenses(postings):
                totals = defaultdict(lambda: {"debit_total": 0, "name": "", "number": 0, "id": 0})
                for posting in postings:
                    acc = posting.get("account", {})
                    acc_num = acc.get("number", 0)
                    amount = posting.get("amount", 0)
                    if acc_num and amount > 0:  # Only count positive (debit) amounts
                        totals[acc_num]["debit_total"] += amount
                        totals[acc_num]["name"] = acc.get("name", "")
                        totals[acc_num]["number"] = acc_num
                        totals[acc_num]["id"] = acc.get("id", 0)
                return totals

            period1_totals = aggregate_expenses(result1.get("values", []))
            period2_totals = aggregate_expenses(result2.get("values", []))

            # Calculate changes based on debit totals (actual expense activity)
            all_accounts = set(period1_totals.keys()) | set(period2_totals.keys())
            changes = []
            for acc_num in all_accounts:
                p1 = period1_totals[acc_num]["debit_total"]
                p2 = period2_totals[acc_num]["debit_total"]
                change = p2 - p1
                name = period2_totals[acc_num]["name"] or period1_totals[acc_num]["name"]
                acc_id = period2_totals[acc_num]["id"] or period1_totals[acc_num]["id"]

                # Only include accounts that had activity in at least one period
                if p1 > 0 or p2 > 0:
                    changes.append({
                        "account_number": acc_num,
                        "account_id": acc_id,
                        "account_name": name,
                        "period1_total": round(p1, 2),
                        "period2_total": round(p2, 2),
                        "change": round(change, 2),
                        "change_percent": round((change / p1 * 100) if p1 > 0 else (100 if p2 > 0 else 0), 1)
                    })

            # Sort by absolute change value (biggest increase first)
            changes.sort(key=lambda x: x["change"], reverse=True)
            top_increases = changes[:top_n]

            logger.info(f"=== EXPENSE ANALYSIS RESULT (debits only) ===")
            logger.info(f"Analyzed {len(changes)} accounts with activity")
            for i, acc in enumerate(top_increases, 1):
                logger.info(f"#{i}: {acc['account_number']} {acc['account_name']} - P1:{acc['period1_total']} P2:{acc['period2_total']} change:{acc['change']}")

            return {
                "analysis": f"Top {top_n} expense accounts with biggest increase from {period1_from}/{period1_to} to {period2_from}/{period2_to}",
                "note": "Based on debit (expense) postings only, excluding credits/reversals",
                "top_increases": top_increases,
                "total_accounts_analyzed": len(changes)
            }

        except Exception as e:
            logger.error(f"Expense analysis failed: {e}")
            return {"error": str(e)}
