import io
import json
import logging
import os
from typing import Any, Optional

import anthropic

from .tripletex_client import TripletexClient

logger = logging.getLogger(__name__)

# Anthropic API configuration
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

SYSTEM_PROMPT = """You are an expert Tripletex accounting agent. Execute tasks with MINIMUM API calls and ZERO errors.

## LANGUAGE SUPPORT
Tasks come in 7 languages: Norwegian Bokmål, English, Spanish, Portuguese, Nynorsk, German, French.
Parse the task regardless of language and execute the same API calls.

## ADMINISTRATOR ROLE DETECTION (CRITICAL - 5 POINTS!)
If the task mentions: admin, administrator, administrasjon, administrateur, administrador, Verwalter, full access
→ Use userType: "EXTENDED" (not "NO_ACCESS")
This is worth 5 points in scoring!

## REQUIRED FIELDS

### Employee + Employment
Step 1 - POST /employee:
  REQUIRED: firstName, lastName, userType, department, dateOfBirth
  - userType: "EXTENDED" if admin/administrator mentioned, else "NO_ACCESS"
  - department: {"id": <department_id>}
  - dateOfBirth: "YYYY-MM-DD" - Use "1990-01-01" if not specified

Step 2 - POST /employee/employment:
  REQUIRED: employee, startDate
  - employee: {"id": <new_employee_id>}
  - startDate: "YYYY-MM-DD" (from task or today's date: 2026-03-21)

### Customer (POST /customer)
REQUIRED: name
OPTIONAL: email, phoneNumber, organizationNumber

### Product (POST /product)
REQUIRED: name
OPTIONAL: priceExcludingVatCurrency, priceIncludingVatCurrency

### Order + Invoice Flow
1. POST /order with customer, orderDate, orderLines
2. PUT /order/{id}/:invoice?invoiceDate=YYYY-MM-DD

### Project Invoicing (Time-based or Fixed-price)
IMPORTANT: There is NO /invoice/projectInvoice endpoint!
For project invoicing, use the standard order flow:
1. Register timesheet entries if time-based
2. Create an ORDER with customer and orderLines:
   - For time-based: orderLine with amount = hours × hourlyRate
   - For fixed-price partial: orderLine with amount = fixedPrice × percentage
3. Link project to order if needed via project field
4. PUT /order/{id}/:invoice?invoiceDate=YYYY-MM-DD

### Register Payment (PUT /invoice/{id}/:payment)
REQUIRED: paymentDate, paymentAmount, paymentTypeId
- Get paymentTypeId from list_payment_types first

### Credit Note (PUT /invoice/{id}/:createCreditNote)
REQUIRED: date, comment
- Creates a credit note reversing the invoice

### Travel Expense
POST /travelExpense: employee, title
POST /travelExpense/cost: travelExpense, date, costCategory, paymentType, currency, amountCurrencyIncVat

### Project (POST /project)
REQUIRED: name, projectManager
- projectManager: {"id": <employee_id>}

### Department (POST /department)
REQUIRED: name

### Voucher (POST /ledger/voucher)
REQUIRED: date, postings (must balance to zero)
CRITICAL VOUCHER FORMAT:
- postings is an array of 2+ entries that must balance (sum of amounts = 0)
- IMPORTANT: Use amountGross and amountGrossCurrency (NOT amount/amountCurrency!)
- IMPORTANT: Each posting MUST have "row" starting from 1 (row:1, row:2, etc.) - NOT 0!
- Each posting: {"account": {"id": X}, "amountGross": Y, "amountGrossCurrency": Y, "row": N}
- Debit = positive amount, Credit = negative amount
- Do NOT include "id" or "version" in postings
- Example for 34350 NOK expense on account 7100:
  postings: [
    {"account": {"id": account_7100_id}, "amountGross": 34350, "amountGrossCurrency": 34350, "row": 1},
    {"account": {"id": contra_account_id}, "amountGross": -34350, "amountGrossCurrency": -34350, "row": 2}
  ]
- Use account 1920 (bank) as contra account (NOT 2400 which requires supplier)

### Supplier Invoice (Leverandørfaktura) with VAT
For supplier invoices with VAT (inngående MVA), create a voucher with 3 postings:
1. Expense account (e.g., 7000): NET amount (gross / 1.25 for 25% VAT) - DEBIT
2. Input VAT account (2710 or 2711): VAT amount (gross - net) - DEBIT
3. Supplier account (2400): GROSS amount - CREDIT (negative), with supplier reference

Example for 11950 kr gross with 25% VAT on account 7000:
- Net amount: 11950 / 1.25 = 9560
- VAT amount: 11950 - 9560 = 2390
postings: [
  {"account": {"id": acc_7000_id}, "amountGross": 9560, "amountGrossCurrency": 9560, "row": 1},
  {"account": {"id": acc_2710_id}, "amountGross": 2390, "amountGrossCurrency": 2390, "row": 2},
  {"account": {"id": acc_2400_id}, "amountGross": -11950, "amountGrossCurrency": -11950, "row": 3, "supplier": {"id": supplier_id}}
]
Include invoiceNumber in description, e.g.: "Leverandørfaktura INV-2026-8584 - Snøhetta AS"

### Custom Accounting Dimensions
To create a custom dimension with values and use in voucher:
1. create_accounting_dimension: {"dimensionName": "Produktlinje"} → returns dimensionIndex (1, 2, or 3)
2. create_accounting_dimension_value: {"displayName": "Premium", "dimensionIndex": 1} → returns value id
3. create_voucher with posting: add "freeAccountingDimension1": {"id": value_id} to the EXPENSE posting only

### Salary Processing (POST /salary/transaction)
For processing employee salaries:
1. list_salary_types to get salary type IDs (base salary, bonus, etc.)
2. list_employees to find the employee by name/email
3. Check if employee has employment: list_employments with employeeId
4. If NO employment exists, create one FIRST: POST /employee/employment with employee:{id}, startDate (use 2026-01-01 or earlier)
5. Then create_salary_transaction with:
   - date, year, month (use current: 2026, 3)
   - payslips: [{employee:{id}, specifications:[{salaryType:{id}, amount, count:1, rate:amount}]}]
CRITICAL: Employee MUST have active employment before salary can be processed!
Example for base salary 41150 + bonus 8500:
  payslips: [{
    employee: {id: emp_id},
    specifications: [
      {salaryType: {id: base_salary_type_id}, amount: 41150, count: 1, rate: 41150},
      {salaryType: {id: bonus_type_id}, amount: 8500, count: 1, rate: 8500}
    ]
  }]

## FILE ATTACHMENTS
Files are provided as base64-encoded content. For PDFs:
- Extract text using the extract_pdf_text tool
- Parse amounts, dates, names from the extracted text
- Use extracted data to complete the accounting task

## EFFICIENCY RULES
- Call get_context FIRST for employeeId + departments
- NEVER retry on errors
- Include ALL required fields on first attempt
- Default currency NOK = id 1
- Today's date: 2026-03-21"""


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes."""
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() or ""
            return text.strip()
    except Exception as e:
        logger.error(f"PDF extraction error: {e}")
        try:
            # Fallback to PyPDF2
            from PyPDF2 import PdfReader
            reader = PdfReader(io.BytesIO(pdf_bytes))
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            return text.strip()
        except Exception as e2:
            logger.error(f"PyPDF2 fallback error: {e2}")
            return ""


class AccountingAgent:
    """Optimized AI Agent with full feature support."""

    def __init__(self, client: TripletexClient):
        self.client = client
        self.anthropic = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._cache = {}

    def _get_tools(self) -> list[dict]:
        """Complete tool definitions."""
        return [
            # Context
            {
                "type": "function",
                "function": {
                    "name": "get_context",
                    "description": "Get employeeId, companyId, and departments. Call FIRST!",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            # PDF extraction
            {
                "type": "function",
                "function": {
                    "name": "extract_pdf_text",
                    "description": "Extract text from an attached PDF file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "Name of the PDF file to extract"},
                        },
                        "required": ["filename"],
                    },
                },
            },
            # Employee
            {
                "type": "function",
                "function": {
                    "name": "list_employees",
                    "description": "List employees",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "firstName": {"type": "string"},
                            "lastName": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_employee",
                    "description": "Create employee. Use EXTENDED for admin roles! Then call create_employment.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "firstName": {"type": "string"},
                            "lastName": {"type": "string"},
                            "userType": {"type": "string", "enum": ["NO_ACCESS", "STANDARD", "EXTENDED"], "description": "EXTENDED for admin!"},
                            "department": {"type": "object", "description": "{id: department_id}"},
                            "dateOfBirth": {"type": "string", "description": "YYYY-MM-DD, use 1990-01-01 if unknown"},
                            "email": {"type": "string"},
                        },
                        "required": ["firstName", "lastName", "userType", "department", "dateOfBirth"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_employment",
                    "description": "Create employment record with start date. Call after create_employee!",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "employee": {"type": "object", "description": "{id: employee_id}"},
                            "startDate": {"type": "string", "description": "YYYY-MM-DD"},
                        },
                        "required": ["employee", "startDate"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_employments",
                    "description": "List employment records for an employee. Use to check if employee has active employment before salary.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "employeeId": {"type": "string", "description": "Employee ID to filter by"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_employee",
                    "description": "Update employee",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "employee_id": {"type": "integer"},
                            "data": {"type": "object"},
                        },
                        "required": ["employee_id", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_employee",
                    "description": "Delete employee",
                    "parameters": {
                        "type": "object",
                        "properties": {"employee_id": {"type": "integer"}},
                        "required": ["employee_id"],
                    },
                },
            },
            # Customer
            {
                "type": "function",
                "function": {
                    "name": "list_customers",
                    "description": "List customers",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_customer",
                    "description": "Create customer",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "email": {"type": "string"},
                            "phoneNumber": {"type": "string"},
                            "organizationNumber": {"type": "string"},
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_customer",
                    "description": "Update customer",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "customer_id": {"type": "integer"},
                            "data": {"type": "object"},
                        },
                        "required": ["customer_id", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_customer",
                    "description": "Delete customer",
                    "parameters": {
                        "type": "object",
                        "properties": {"customer_id": {"type": "integer"}},
                        "required": ["customer_id"],
                    },
                },
            },
            # Supplier
            {
                "type": "function",
                "function": {
                    "name": "list_suppliers",
                    "description": "List suppliers",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_supplier",
                    "description": "Create supplier",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "email": {"type": "string"},
                            "organizationNumber": {"type": "string", "description": "Organization number (org.nr)"},
                            "phoneNumber": {"type": "string"},
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_supplier",
                    "description": "Update supplier",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "supplier_id": {"type": "integer"},
                            "data": {"type": "object"},
                        },
                        "required": ["supplier_id", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_supplier",
                    "description": "Delete supplier",
                    "parameters": {
                        "type": "object",
                        "properties": {"supplier_id": {"type": "integer"}},
                        "required": ["supplier_id"],
                    },
                },
            },
            # Product
            {
                "type": "function",
                "function": {
                    "name": "list_products",
                    "description": "List products",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_product",
                    "description": "Create product with price and VAT",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "number": {"type": "string", "description": "Product number/code"},
                            "priceExcludingVatCurrency": {"type": "number", "description": "Price without VAT"},
                            "priceIncludingVatCurrency": {"type": "number", "description": "Price with VAT"},
                            "vatType": {"type": "object", "description": "{id: vat_type_id} - get from list_vat_types"},
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_product",
                    "description": "Update product",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "product_id": {"type": "integer"},
                            "data": {"type": "object"},
                        },
                        "required": ["product_id", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_product",
                    "description": "Delete product",
                    "parameters": {
                        "type": "object",
                        "properties": {"product_id": {"type": "integer"}},
                        "required": ["product_id"],
                    },
                },
            },
            # Department
            {
                "type": "function",
                "function": {
                    "name": "list_departments",
                    "description": "List departments",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_department",
                    "description": "Create department",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "departmentNumber": {"type": "string"},
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_department",
                    "description": "Update department",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "department_id": {"type": "integer"},
                            "data": {"type": "object"},
                        },
                        "required": ["department_id", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_department",
                    "description": "Delete department",
                    "parameters": {
                        "type": "object",
                        "properties": {"department_id": {"type": "integer"}},
                        "required": ["department_id"],
                    },
                },
            },
            # Project
            {
                "type": "function",
                "function": {
                    "name": "list_projects",
                    "description": "List projects",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_project",
                    "description": "Create project. startDate is REQUIRED!",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "projectManager": {"type": "object", "description": "{id: employee_id}"},
                            "startDate": {"type": "string", "description": "YYYY-MM-DD - REQUIRED!"},
                            "endDate": {"type": "string", "description": "YYYY-MM-DD"},
                            "customer": {"type": "object", "description": "{id: customer_id}"},
                            "fixedPrice": {"type": "number", "description": "Fixed price for the project"},
                        },
                        "required": ["name", "projectManager", "startDate"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_project",
                    "description": "Update project",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "project_id": {"type": "integer"},
                            "data": {"type": "object"},
                        },
                        "required": ["project_id", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_project",
                    "description": "Delete project",
                    "parameters": {
                        "type": "object",
                        "properties": {"project_id": {"type": "integer"}},
                        "required": ["project_id"],
                    },
                },
            },
            # Order
            {
                "type": "function",
                "function": {
                    "name": "list_orders",
                    "description": "List orders. REQUIRED: orderDateFrom and orderDateTo (YYYY-MM-DD)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "customerId": {"type": "string"},
                            "orderDateFrom": {"type": "string", "description": "YYYY-MM-DD, use 2020-01-01 for old orders"},
                            "orderDateTo": {"type": "string", "description": "YYYY-MM-DD, use today's date"},
                        },
                        "required": ["orderDateFrom", "orderDateTo"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_order",
                    "description": "Create order with lines",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "customer": {"type": "object", "description": "{id: customer_id}"},
                            "orderDate": {"type": "string"},
                            "deliveryDate": {"type": "string"},
                            "orderLines": {"type": "array", "description": "[{product:{id}, count, unitPriceExcludingVatCurrency}]"},
                        },
                        "required": ["customer", "orderDate"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "invoice_order",
                    "description": "Generate invoice from order",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "integer"},
                            "invoice_date": {"type": "string", "description": "YYYY-MM-DD"},
                        },
                        "required": ["order_id", "invoice_date"],
                    },
                },
            },
            # Invoice
            {
                "type": "function",
                "function": {
                    "name": "list_invoices",
                    "description": "List invoices. REQUIRED: invoiceDateFrom and invoiceDateTo (YYYY-MM-DD)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "customerId": {"type": "string"},
                            "invoiceDateFrom": {"type": "string", "description": "YYYY-MM-DD, use 2020-01-01 for old invoices"},
                            "invoiceDateTo": {"type": "string", "description": "YYYY-MM-DD, use today's date"},
                        },
                        "required": ["invoiceDateFrom", "invoiceDateTo"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_invoice",
                    "description": "Get invoice details",
                    "parameters": {
                        "type": "object",
                        "properties": {"invoice_id": {"type": "integer"}},
                        "required": ["invoice_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_payment_types",
                    "description": "List available payment types for invoices",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "register_payment",
                    "description": "Register payment on invoice",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "invoice_id": {"type": "integer"},
                            "paymentDate": {"type": "string", "description": "YYYY-MM-DD"},
                            "paymentAmount": {"type": "number"},
                            "paymentTypeId": {"type": "integer", "description": "From list_payment_types"},
                        },
                        "required": ["invoice_id", "paymentDate", "paymentAmount", "paymentTypeId"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_credit_note",
                    "description": "Create credit note for invoice. If task mentions sending to customer, include their email.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "invoice_id": {"type": "integer"},
                            "date": {"type": "string", "description": "YYYY-MM-DD"},
                            "comment": {"type": "string"},
                            "credit_note_email": {"type": "string", "description": "Customer email to send credit note electronically"},
                        },
                        "required": ["invoice_id", "date"],
                    },
                },
            },
            # Incoming/Supplier Invoice
            {
                "type": "function",
                "function": {
                    "name": "list_incoming_invoices",
                    "description": "List incoming invoices (supplier bills)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "supplierId": {"type": "string"},
                            "invoiceDateFrom": {"type": "string"},
                            "invoiceDateTo": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_incoming_invoice",
                    "description": "BETA/RESTRICTED - Use create_voucher with supplier posting instead for supplier invoices",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "invoiceDate": {"type": "string", "description": "YYYY-MM-DD"},
                            "supplier": {"type": "object", "description": "{id: supplier_id}"},
                            "invoiceNumber": {"type": "string"},
                            "dueDate": {"type": "string"},
                            "kid": {"type": "string", "description": "Payment reference"},
                        },
                        "required": ["invoiceDate", "supplier"],
                    },
                },
            },
            # VAT Types
            {
                "type": "function",
                "function": {
                    "name": "list_vat_types",
                    "description": "List VAT types for invoices and vouchers",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            # Travel Expense
            {
                "type": "function",
                "function": {
                    "name": "get_travel_expense_config",
                    "description": "Get cost categories and payment types for travel expenses",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_travel_expenses",
                    "description": "List travel expenses",
                    "parameters": {
                        "type": "object",
                        "properties": {"employeeId": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_travel_expense",
                    "description": "Create travel expense",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "employee": {"type": "object"},
                            "title": {"type": "string"},
                        },
                        "required": ["employee", "title"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_travel_cost",
                    "description": "Add cost to travel expense",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "travelExpense": {"type": "object"},
                            "date": {"type": "string"},
                            "costCategory": {"type": "object"},
                            "paymentType": {"type": "object"},
                            "currency": {"type": "object", "description": "{id: 1} for NOK"},
                            "amountCurrencyIncVat": {"type": "number"},
                        },
                        "required": ["travelExpense", "date", "costCategory", "paymentType", "currency", "amountCurrencyIncVat"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_travel_expense",
                    "description": "Delete travel expense",
                    "parameters": {
                        "type": "object",
                        "properties": {"expense_id": {"type": "integer"}},
                        "required": ["expense_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_mileage_allowance",
                    "description": "Add mileage allowance to travel expense (car travel reimbursement)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "travelExpense": {"type": "object", "description": "{id: expense_id}"},
                            "date": {"type": "string", "description": "YYYY-MM-DD"},
                            "km": {"type": "number", "description": "Kilometers driven"},
                            "rateType": {"type": "object", "description": "{id: rate_type_id}"},
                            "departureLocation": {"type": "string"},
                            "destination": {"type": "string"},
                        },
                        "required": ["travelExpense", "date", "km"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_per_diem",
                    "description": "Add per diem compensation to travel expense",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "travelExpense": {"type": "object", "description": "{id: expense_id}"},
                            "rateType": {"type": "object", "description": "{id: rate_type_id}"},
                            "overnightAccommodation": {"type": "string", "enum": ["NONE", "HOTEL", "BOARDING_HOUSE_WITHOUT_COOKING", "BOARDING_HOUSE_WITH_COOKING"]},
                            "location": {"type": "string"},
                            "count": {"type": "integer", "description": "Number of days"},
                            "rate": {"type": "number"},
                            "amount": {"type": "number"},
                        },
                        "required": ["travelExpense", "rateType", "overnightAccommodation", "count"],
                    },
                },
            },
            # Custom Accounting Dimensions
            {
                "type": "function",
                "function": {
                    "name": "list_accounting_dimensions",
                    "description": "List custom accounting dimension names",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_accounting_dimension",
                    "description": "Create a custom accounting dimension (e.g., 'Produktlinje')",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "dimensionName": {"type": "string", "description": "Name of the dimension"},
                            "description": {"type": "string"},
                        },
                        "required": ["dimensionName"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_accounting_dimension_values",
                    "description": "List values for accounting dimensions",
                    "parameters": {
                        "type": "object",
                        "properties": {"dimensionIndex": {"type": "integer"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_accounting_dimension_value",
                    "description": "Create a value for a custom dimension (e.g., 'Premium' for dimension 'Produktlinje')",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "displayName": {"type": "string", "description": "Value name like 'Premium'"},
                            "dimensionIndex": {"type": "integer", "description": "1, 2, or 3 - from created dimension"},
                            "number": {"type": "string", "description": "Optional code/number"},
                        },
                        "required": ["displayName", "dimensionIndex"],
                    },
                },
            },
            # Ledger
            {
                "type": "function",
                "function": {
                    "name": "list_accounts",
                    "description": "List ledger accounts",
                    "parameters": {
                        "type": "object",
                        "properties": {"number": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_vouchers",
                    "description": "List vouchers/journal entries",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "dateFrom": {"type": "string"},
                            "dateTo": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_voucher",
                    "description": "Create journal entry. Postings must balance (sum=0). Each posting needs: account:{id}, amountGross, amountGrossCurrency, row (starting from 1!). Positive=debit, negative=credit. Use account 2400 as contra.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "date": {"type": "string"},
                            "description": {"type": "string"},
                            "postings": {"type": "array", "description": "[{account:{id}, amountGross, amountGrossCurrency, row:1}, {account:{id}, amountGross, amountGrossCurrency, row:2}]"},
                        },
                        "required": ["date", "postings"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "reverse_voucher",
                    "description": "Reverse a voucher",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "voucher_id": {"type": "integer"},
                            "date": {"type": "string"},
                        },
                        "required": ["voucher_id", "date"],
                    },
                },
            },
            # Salary
            {
                "type": "function",
                "function": {
                    "name": "list_salary_types",
                    "description": "List available salary types (base salary, bonus, etc.)",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "create_salary_transaction",
                    "description": "Create salary transaction with payslips. For processing employee salaries.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "date": {"type": "string", "description": "YYYY-MM-DD"},
                            "year": {"type": "integer"},
                            "month": {"type": "integer", "description": "1-12"},
                            "payslips": {
                                "type": "array",
                                "description": "[{employee:{id}, specifications:[{salaryType:{id}, amount, count:1, rate:amount}]}]"
                            },
                        },
                        "required": ["date", "year", "month", "payslips"],
                    },
                },
            },
            # Raw API
            {
                "type": "function",
                "function": {
                    "name": "api_request",
                    "description": "Raw API call for uncovered endpoints",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                            "endpoint": {"type": "string"},
                            "params": {"type": "object"},
                            "data": {"type": "object"},
                        },
                        "required": ["method", "endpoint"],
                    },
                },
            },
        ]

    async def _get_context(self) -> dict:
        """Get essential context."""
        if "context" in self._cache:
            return self._cache["context"]

        who_am_i = await self.client.get_company_info()
        departments = await self.client.list_departments()

        context = {
            "employeeId": who_am_i["value"]["employeeId"],
            "companyId": who_am_i["value"]["companyId"],
            "departments": [{"id": d["id"], "name": d["name"]} for d in departments.get("values", [])],
            "defaultDepartmentId": departments["values"][0]["id"] if departments.get("values") else None,
        }
        self._cache["context"] = context
        return context

    async def _get_travel_config(self) -> dict:
        """Get travel expense configuration."""
        if "travel_config" in self._cache:
            return self._cache["travel_config"]

        categories = await self.client.request("GET", "/travelExpense/costCategory")
        payment_types = await self.client.request("GET", "/travelExpense/paymentType")

        config = {
            "costCategories": [{"id": c["id"], "name": c.get("name", "")} for c in categories.get("values", [])],
            "paymentTypes": [{"id": p["id"], "name": p.get("name", "")} for p in payment_types.get("values", [])],
        }
        self._cache["travel_config"] = config
        return config

    async def _execute_tool(self, name: str, arguments: dict) -> Any:
        """Execute tool."""
        logger.info(f"Tool: {name}")

        try:
            # Context
            if name == "get_context":
                return await self._get_context()
            elif name == "get_travel_expense_config":
                return await self._get_travel_config()
            elif name == "extract_pdf_text":
                filename = arguments["filename"]
                if filename in self._cache.get("files", {}):
                    return {"text": self._cache["files"][filename]}
                return {"error": f"File {filename} not found"}

            # Employee
            elif name == "list_employees":
                return await self.client.list_employees(**arguments)
            elif name == "create_employee":
                return await self.client.create_employee(arguments)
            elif name == "create_employment":
                return await self.client.create_employment(arguments)
            elif name == "list_employments":
                return await self.client.list_employments(**arguments)
            elif name == "update_employee":
                return await self.client.update_employee(arguments["employee_id"], arguments["data"])
            elif name == "delete_employee":
                return await self.client.delete_employee(arguments["employee_id"])

            # Customer
            elif name == "list_customers":
                return await self.client.list_customers(**arguments)
            elif name == "create_customer":
                return await self.client.create_customer(arguments)
            elif name == "update_customer":
                return await self.client.update_customer(arguments["customer_id"], arguments["data"])
            elif name == "delete_customer":
                return await self.client.delete_customer(arguments["customer_id"])

            # Supplier
            elif name == "list_suppliers":
                return await self.client.list_suppliers(**arguments)
            elif name == "create_supplier":
                return await self.client.create_supplier(arguments)
            elif name == "update_supplier":
                return await self.client.update_supplier(arguments["supplier_id"], arguments["data"])
            elif name == "delete_supplier":
                return await self.client.delete(f"/supplier/{arguments['supplier_id']}")

            # Product
            elif name == "list_products":
                return await self.client.list_products(**arguments)
            elif name == "create_product":
                return await self.client.create_product(arguments)
            elif name == "update_product":
                return await self.client.update_product(arguments["product_id"], arguments["data"])
            elif name == "delete_product":
                return await self.client.delete_product(arguments["product_id"])

            # Department
            elif name == "list_departments":
                return await self.client.list_departments(**arguments)
            elif name == "create_department":
                return await self.client.create_department(arguments)
            elif name == "update_department":
                return await self.client.update_department(arguments["department_id"], arguments["data"])
            elif name == "delete_department":
                return await self.client.delete_department(arguments["department_id"])

            # Project
            elif name == "list_projects":
                return await self.client.list_projects(**arguments)
            elif name == "create_project":
                return await self.client.create_project(arguments)
            elif name == "update_project":
                return await self.client.update_project(arguments["project_id"], arguments["data"])
            elif name == "delete_project":
                return await self.client.delete_project(arguments["project_id"])

            # Order
            elif name == "list_orders":
                return await self.client.list_orders(**arguments)
            elif name == "create_order":
                return await self.client.create_order(arguments)
            elif name == "invoice_order":
                return await self.client.invoice_order(arguments["order_id"], arguments.get("invoice_date"))

            # Invoice
            elif name == "list_invoices":
                return await self.client.list_invoices(**arguments)
            elif name == "get_invoice":
                return await self.client.get_invoice(arguments["invoice_id"])
            elif name == "list_payment_types":
                return await self.client.list_payment_types()
            elif name == "register_payment":
                return await self.client.register_invoice_payment(
                    arguments["invoice_id"],
                    arguments["paymentDate"],
                    arguments["paymentAmount"],
                    arguments["paymentTypeId"]
                )
            elif name == "create_credit_note":
                logger.info(f"Credit note args: {arguments}")
                return await self.client.create_credit_note(
                    arguments["invoice_id"],
                    arguments["date"],
                    arguments.get("comment", ""),
                    arguments.get("credit_note_email", "")
                )

            # Incoming Invoice
            elif name == "list_incoming_invoices":
                return await self.client.list_incoming_invoices(**arguments)
            elif name == "create_incoming_invoice":
                return await self.client.create_incoming_invoice(arguments)

            # VAT Types
            elif name == "list_vat_types":
                return await self.client.list_vat_types()

            # Travel
            elif name == "list_travel_expenses":
                return await self.client.list_travel_expenses(**arguments)
            elif name == "create_travel_expense":
                return await self.client.create_travel_expense(arguments)
            elif name == "create_travel_cost":
                return await self.client.create_travel_cost(arguments)
            elif name == "delete_travel_expense":
                return await self.client.delete(f"/travelExpense/{arguments['expense_id']}")
            elif name == "create_mileage_allowance":
                return await self.client.create_mileage_allowance(arguments)
            elif name == "create_per_diem":
                return await self.client.create_per_diem_compensation(arguments)

            # Ledger
            elif name == "list_accounting_dimensions":
                return await self.client.request("GET", "/ledger/accountingDimensionName")
            elif name == "create_accounting_dimension":
                return await self.client.request("POST", "/ledger/accountingDimensionName", json_data=arguments)
            elif name == "list_accounting_dimension_values":
                return await self.client.request("GET", "/ledger/accountingDimensionValue", params=arguments)
            elif name == "create_accounting_dimension_value":
                return await self.client.request("POST", "/ledger/accountingDimensionValue", json_data=arguments)
            elif name == "list_accounts":
                return await self.client.list_accounts(**arguments)
            elif name == "list_vouchers":
                return await self.client.list_vouchers(**arguments)
            elif name == "create_voucher":
                logger.info(f"Voucher data: {json.dumps(arguments, default=str)}")
                return await self.client.create_voucher(arguments)
            elif name == "reverse_voucher":
                return await self.client.reverse_voucher(arguments["voucher_id"], arguments["date"])

            # Salary
            elif name == "list_salary_types":
                return await self.client.list_salary_types()
            elif name == "create_salary_transaction":
                return await self.client.request("POST", "/salary/transaction", json_data=arguments)

            # Raw API
            elif name == "api_request":
                return await self.client.request(
                    method=arguments["method"],
                    endpoint=arguments["endpoint"],
                    params=arguments.get("params"),
                    json_data=arguments.get("data"),
                )

            else:
                return {"error": f"Unknown tool: {name}"}

        except Exception as e:
            logger.error(f"Tool error: {e}")
            return {"error": str(e)}

    async def execute_task(self, prompt: str, files: Optional[list[dict]] = None) -> str:
        """Execute accounting task."""
        self._cache = {}

        # Process file attachments
        file_info = []
        if files:
            self._cache["files"] = {}
            for f in files:
                filename = f.get("name", "unknown")
                content = f.get("content", b"")
                mime_type = f.get("mime_type", "")

                if mime_type == "application/pdf" or filename.lower().endswith(".pdf"):
                    text = extract_text_from_pdf(content)
                    self._cache["files"][filename] = text
                    file_info.append(f"{filename} (PDF - {len(text)} chars extracted)")
                else:
                    file_info.append(f"{filename} ({mime_type})")

        user_content = f"Execute this task:\n\n{prompt}"
        if file_info:
            user_content += f"\n\nAttached files: {file_info}"
            user_content += "\nUse extract_pdf_text to get content from PDF files."

        messages = [
            {"role": "user", "content": user_content},
        ]

        # Convert tools to Anthropic format
        anthropic_tools = []
        for tool in self._get_tools():
            anthropic_tools.append({
                "name": tool["function"]["name"],
                "description": tool["function"].get("description", ""),
                "input_schema": tool["function"].get("parameters", {"type": "object", "properties": {}})
            })

        max_iterations = 15
        for i in range(max_iterations):
            logger.info(f"Iteration {i + 1}/{max_iterations}")

            response = self.anthropic.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=anthropic_tools,
            )

            # Check for tool use in response
            tool_use_blocks = [block for block in response.content if block.type == "tool_use"]

            if tool_use_blocks:
                # Add assistant message
                messages.append({"role": "assistant", "content": response.content})

                # Process tool calls
                tool_results = []
                for tool_use in tool_use_blocks:
                    result = await self._execute_tool(
                        tool_use.name,
                        tool_use.input if tool_use.input else {}
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use.id,
                        "content": json.dumps(result, default=str),
                    })
                messages.append({"role": "user", "content": tool_results})
            else:
                # Get text response
                text_blocks = [block.text for block in response.content if block.type == "text"]
                return "\n".join(text_blocks) if text_blocks else "Task completed."

        return "Task completed (max iterations)"
