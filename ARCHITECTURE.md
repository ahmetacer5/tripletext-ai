# Accounting Agent v3 - Improved Architecture

## Current Issues (v2)
1. Monolithic agent file (~1200 lines)
2. LLM sometimes ignores context instructions
3. Unnecessary API calls and retries
4. No caching of common lookups
5. Generic tool handling

## Proposed Architecture

### 1. Task Classification Layer
Pre-classify task type BEFORE running LLM to select optimal strategy:
- `employee_create` - Create employee with employment
- `customer_invoice` - Create order and invoice
- `project_lifecycle` - Full project with time, costs, invoice
- `supplier_invoice` - VAT-aware supplier invoice
- `travel_expense` - Travel expense with costs
- `ledger_analysis` - Analyze postings, create reports
- etc.

### 2. Workflow Engine
Each task type has a defined workflow with steps:
```python
WORKFLOWS = {
    "customer_invoice": [
        {"step": "ensure_customer", "required": True},
        {"step": "ensure_product", "required": True},
        {"step": "create_order", "required": True},
        {"step": "add_order_lines", "required": True},
        {"step": "create_invoice", "required": True},
    ]
}
```

### 3. Data Extraction Layer
Extract structured data from prompt BEFORE execution:
```python
{
    "task_type": "customer_invoice",
    "customer": {"name": "Acme AS", "org_no": "123456789"},
    "products": [{"name": "Consulting", "price": 1000, "qty": 10}],
    "invoice_date": "2026-03-20"
}
```

### 4. Smart Caching
Cache common lookups per session:
- Account IDs (1920, 2400, 2710, etc.)
- VAT types
- Payment types
- Existing employees/customers/suppliers

### 5. Modular Tool Handlers
Separate handlers per domain:
```
src/
  handlers/
    employee.py
    customer.py
    invoice.py
    project.py
    voucher.py
    travel.py
```

### 6. File Structure
```
accounting-challenge-2/
├── src/
│   ├── main.py              # FastAPI endpoint
│   ├── agent_v3.py          # Main orchestrator
│   ├── classifier.py        # Task classification
│   ├── extractor.py         # Data extraction from prompt
│   ├── workflows.py         # Workflow definitions
│   ├── cache.py             # Smart caching
│   ├── tripletex_client.py  # API client (unchanged)
│   └── handlers/
│       ├── __init__.py
│       ├── base.py          # Base handler
│       ├── employee.py
│       ├── customer.py
│       ├── invoice.py
│       ├── project.py
│       ├── voucher.py
│       └── travel.py
├── Dockerfile
└── requirements.txt
```

## Key Improvements

### A. Deterministic Steps
Where possible, use deterministic code instead of LLM:
- Account lookups → cache + direct query
- VAT calculations → code, not LLM
- Date formatting → code

### B. LLM for Intelligence Only
Use LLM only for:
- Understanding natural language requirements
- Extracting entities from text
- Handling ambiguous cases
- File/PDF content extraction

### C. Fewer API Calls
- Pre-fetch common data at start
- Cache everything
- Batch operations where possible

### D. Better Error Recovery
- Parse error messages
- Apply known fixes automatically
- Only retry with corrected data
