import httpx
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class TripletexClient:
    """Comprehensive client for interacting with the Tripletex API."""

    def __init__(self, base_url: str, session_token: str):
        self.base_url = base_url.rstrip("/")
        self.session_token = session_token
        self.auth = ("0", session_token)
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                auth=self.auth,
                headers={"Content-Type": "application/json"},
                timeout=60.0
            )
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    async def request(
        self,
        method: str,
        endpoint: str,
        params: Optional[dict] = None,
        json_data: Optional[dict] = None,
        **kwargs
    ) -> dict:
        """Make an API request to Tripletex."""
        client = await self._get_client()
        url = f"{self.base_url}{endpoint}"

        logger.info(f"API Request: {method} {url}")
        if json_data:
            logger.debug(f"Request body: {json_data}")

        response = await client.request(
            method=method,
            url=url,
            params=params,
            json=json_data,
            **kwargs
        )

        logger.info(f"Response status: {response.status_code}")

        if response.status_code >= 400:
            error_detail = response.text
            try:
                error_json = response.json()
                # Extract detailed error messages from Tripletex response
                if isinstance(error_json, dict):
                    msg = error_json.get("message", "")
                    validation = error_json.get("validationMessages", [])
                    if validation:
                        msg = f"{msg} - {validation}"
                    error_detail = msg or error_detail
            except Exception:
                pass
            logger.error(f"API Error ({response.status_code}): {error_detail}")
            response.raise_for_status()

        if response.content:
            return response.json()
        return {}

    async def get(self, endpoint: str, params: Optional[dict] = None) -> dict:
        return await self.request("GET", endpoint, params=params)

    async def post(self, endpoint: str, data: dict) -> dict:
        return await self.request("POST", endpoint, json_data=data)

    async def put(self, endpoint: str, data: Optional[dict] = None) -> dict:
        return await self.request("PUT", endpoint, json_data=data or {})

    async def delete(self, endpoint: str) -> dict:
        return await self.request("DELETE", endpoint)

    # ============ Company & Authentication ============
    async def get_company_info(self) -> dict:
        return await self.get("/token/session/%3EwhoAmI")

    async def get_company(self, company_id: int) -> dict:
        return await self.get(f"/company/{company_id}")

    # ============ Employee Operations ============
    async def list_employees(self, **params) -> dict:
        return await self.get("/employee", params=params)

    async def get_employee(self, employee_id: int) -> dict:
        return await self.get(f"/employee/{employee_id}")

    async def create_employee(self, data: dict) -> dict:
        return await self.post("/employee", data)

    async def update_employee(self, employee_id: int, data: dict) -> dict:
        return await self.put(f"/employee/{employee_id}", data)

    async def delete_employee(self, employee_id: int) -> dict:
        return await self.delete(f"/employee/{employee_id}")

    # ============ Employment Operations ============
    async def list_employments(self, **params) -> dict:
        return await self.get("/employee/employment", params=params)

    async def get_employment(self, employment_id: int) -> dict:
        return await self.get(f"/employee/employment/{employment_id}")

    async def create_employment(self, data: dict) -> dict:
        return await self.post("/employee/employment", data)

    async def update_employment(self, employment_id: int, data: dict) -> dict:
        return await self.put(f"/employee/employment/{employment_id}", data)

    # ============ Employment Details ============
    async def list_employment_details(self, **params) -> dict:
        return await self.get("/employee/employment/details", params=params)

    async def create_employment_details(self, data: dict) -> dict:
        return await self.post("/employee/employment/details", data)

    # ============ Customer Operations ============
    async def list_customers(self, **params) -> dict:
        return await self.get("/customer", params=params)

    async def get_customer(self, customer_id: int) -> dict:
        return await self.get(f"/customer/{customer_id}")

    async def create_customer(self, data: dict) -> dict:
        return await self.post("/customer", data)

    async def update_customer(self, customer_id: int, data: dict) -> dict:
        return await self.put(f"/customer/{customer_id}", data)

    async def delete_customer(self, customer_id: int) -> dict:
        return await self.delete(f"/customer/{customer_id}")

    # ============ Supplier Operations ============
    async def list_suppliers(self, **params) -> dict:
        return await self.get("/supplier", params=params)

    async def get_supplier(self, supplier_id: int) -> dict:
        return await self.get(f"/supplier/{supplier_id}")

    async def create_supplier(self, data: dict) -> dict:
        return await self.post("/supplier", data)

    async def update_supplier(self, supplier_id: int, data: dict) -> dict:
        return await self.put(f"/supplier/{supplier_id}", data)

    # ============ Product Operations ============
    async def list_products(self, **params) -> dict:
        return await self.get("/product", params=params)

    async def get_product(self, product_id: int) -> dict:
        return await self.get(f"/product/{product_id}")

    async def create_product(self, data: dict) -> dict:
        return await self.post("/product", data)

    async def update_product(self, product_id: int, data: dict) -> dict:
        return await self.put(f"/product/{product_id}", data)

    async def delete_product(self, product_id: int) -> dict:
        return await self.delete(f"/product/{product_id}")

    # ============ Product Group Operations ============
    async def list_product_groups(self, **params) -> dict:
        return await self.get("/product/group", params=params)

    async def create_product_group(self, data: dict) -> dict:
        return await self.post("/product/group", data)

    # ============ Order Operations ============
    async def list_orders(self, **params) -> dict:
        return await self.get("/order", params=params)

    async def get_order(self, order_id: int) -> dict:
        return await self.get(f"/order/{order_id}")

    async def create_order(self, data: dict) -> dict:
        return await self.post("/order", data)

    async def update_order(self, order_id: int, data: dict) -> dict:
        return await self.put(f"/order/{order_id}", data)

    async def invoice_order(self, order_id: int, invoice_date: str = None) -> dict:
        params = {}
        if invoice_date:
            params["invoiceDate"] = invoice_date
        return await self.request("PUT", f"/order/{order_id}/:invoice", params=params)

    # ============ Order Line Operations ============
    async def list_order_lines(self, **params) -> dict:
        return await self.get("/order/orderline", params=params)

    async def create_order_line(self, data: dict) -> dict:
        return await self.post("/order/orderline", data)

    async def update_order_line(self, line_id: int, data: dict) -> dict:
        return await self.put(f"/order/orderline/{line_id}", data)

    async def delete_order_line(self, line_id: int) -> dict:
        return await self.delete(f"/order/orderline/{line_id}")

    # ============ Invoice Operations ============
    async def list_invoices(self, **params) -> dict:
        return await self.get("/invoice", params=params)

    async def get_invoice(self, invoice_id: int) -> dict:
        return await self.get(f"/invoice/{invoice_id}")

    async def create_invoice(self, data: dict) -> dict:
        return await self.post("/invoice", data)

    async def send_invoice(self, invoice_id: int, send_type: str = "EMAIL") -> dict:
        """Send invoice. sendType is a query parameter."""
        return await self.request("PUT", f"/invoice/{invoice_id}/:send", params={"sendType": send_type})

    async def create_credit_note(self, invoice_id: int, date: str, comment: str = "", credit_note_email: str = "") -> dict:
        """Create credit note for an invoice. All params are query parameters, not body."""
        params = {"date": date}
        if comment:
            params["comment"] = comment
        if credit_note_email:
            params["creditNoteEmail"] = credit_note_email
        return await self.request("PUT", f"/invoice/{invoice_id}/:createCreditNote", params=params)

    # ============ Invoice Payment Operations ============
    async def register_invoice_payment(self, invoice_id: int, payment_date: str, paid_amount: float, payment_type_id: int) -> dict:
        """Register payment on invoice. Parameters are query params, not body."""
        params = {
            "paymentDate": payment_date,
            "paidAmount": paid_amount,
            "paymentTypeId": payment_type_id
        }
        return await self.request("PUT", f"/invoice/{invoice_id}/:payment", params=params)

    async def list_payment_types(self, **params) -> dict:
        return await self.get("/invoice/paymentType", params=params)

    # ============ Travel Expense Operations ============
    async def list_travel_expenses(self, **params) -> dict:
        return await self.get("/travelExpense", params=params)

    async def get_travel_expense(self, expense_id: int) -> dict:
        return await self.get(f"/travelExpense/{expense_id}")

    async def create_travel_expense(self, data: dict) -> dict:
        return await self.post("/travelExpense", data)

    async def update_travel_expense(self, expense_id: int, data: dict) -> dict:
        return await self.put(f"/travelExpense/{expense_id}", data)

    async def deliver_travel_expense(self, expense_id: int) -> dict:
        return await self.put(f"/travelExpense/:deliver", {"id": expense_id})

    async def approve_travel_expense(self, expense_id: int) -> dict:
        return await self.put(f"/travelExpense/:approve", {"id": expense_id})

    # ============ Travel Expense Cost Operations ============
    async def list_travel_costs(self, **params) -> dict:
        return await self.get("/travelExpense/cost", params=params)

    async def create_travel_cost(self, data: dict) -> dict:
        return await self.post("/travelExpense/cost", data)

    async def update_travel_cost(self, cost_id: int, data: dict) -> dict:
        return await self.put(f"/travelExpense/cost/{cost_id}", data)

    # ============ Travel Expense Mileage Operations ============
    async def list_mileage_allowances(self, **params) -> dict:
        return await self.get("/travelExpense/mileageAllowance", params=params)

    async def create_mileage_allowance(self, data: dict) -> dict:
        return await self.post("/travelExpense/mileageAllowance", data)

    # ============ Travel Expense Per Diem Operations ============
    async def list_per_diem_compensations(self, **params) -> dict:
        return await self.get("/travelExpense/perDiemCompensation", params=params)

    async def create_per_diem_compensation(self, data: dict) -> dict:
        return await self.post("/travelExpense/perDiemCompensation", data)

    # ============ Project Operations ============
    async def list_projects(self, **params) -> dict:
        return await self.get("/project", params=params)

    async def get_project(self, project_id: int) -> dict:
        return await self.get(f"/project/{project_id}")

    async def create_project(self, data: dict) -> dict:
        return await self.post("/project", data)

    async def update_project(self, project_id: int, data: dict) -> dict:
        return await self.put(f"/project/{project_id}", data)

    async def delete_project(self, project_id: int) -> dict:
        return await self.delete(f"/project/{project_id}")

    # ============ Project Category Operations ============
    async def list_project_categories(self, **params) -> dict:
        return await self.get("/project/category", params=params)

    async def create_project_category(self, data: dict) -> dict:
        return await self.post("/project/category", data)

    # ============ Department Operations ============
    async def list_departments(self, **params) -> dict:
        return await self.get("/department", params=params)

    async def get_department(self, department_id: int) -> dict:
        return await self.get(f"/department/{department_id}")

    async def create_department(self, data: dict) -> dict:
        return await self.post("/department", data)

    async def update_department(self, department_id: int, data: dict) -> dict:
        return await self.put(f"/department/{department_id}", data)

    async def delete_department(self, department_id: int) -> dict:
        return await self.delete(f"/department/{department_id}")

    # ============ Ledger Account Operations ============
    async def list_accounts(self, **params) -> dict:
        return await self.get("/ledger/account", params=params)

    async def get_account(self, account_id: int) -> dict:
        return await self.get(f"/ledger/account/{account_id}")

    async def create_account(self, data: dict) -> dict:
        return await self.post("/ledger/account", data)

    async def update_account(self, account_id: int, data: dict) -> dict:
        return await self.put(f"/ledger/account/{account_id}", data)

    # ============ Voucher Operations (Journal Entries) ============
    async def list_vouchers(self, **params) -> dict:
        return await self.get("/ledger/voucher", params=params)

    async def get_voucher(self, voucher_id: int) -> dict:
        return await self.get(f"/ledger/voucher/{voucher_id}")

    async def create_voucher(self, data: dict) -> dict:
        return await self.post("/ledger/voucher", data)

    async def reverse_voucher(self, voucher_id: int, date: str) -> dict:
        return await self.request("PUT", f"/ledger/voucher/{voucher_id}/:reverse", params={"date": date})

    # ============ Posting Operations ============
    async def list_postings(self, **params) -> dict:
        # Include supplier info for correction tasks
        if "fields" not in params:
            params["fields"] = "id,voucher(id),date,description,account(id,number),amount,amountGross,vatType(id,name,percentage),supplier(id,name),row"
        return await self.get("/ledger/posting", params=params)

    # ============ VAT Type Operations ============
    async def list_vat_types(self, **params) -> dict:
        return await self.get("/ledger/vatType", params=params)

    async def get_vat_type(self, vat_type_id: int) -> dict:
        return await self.get(f"/ledger/vatType/{vat_type_id}")

    # ============ Currency Operations ============
    async def list_currencies(self, **params) -> dict:
        return await self.get("/currency", params=params)

    async def get_currency(self, currency_id: int) -> dict:
        return await self.get(f"/currency/{currency_id}")

    # ============ Contact Operations ============
    async def list_contacts(self, **params) -> dict:
        return await self.get("/contact", params=params)

    async def create_contact(self, data: dict) -> dict:
        return await self.post("/contact", data)

    # ============ Address Operations ============
    async def get_address(self, address_id: int) -> dict:
        return await self.get(f"/address/{address_id}")

    async def update_address(self, address_id: int, data: dict) -> dict:
        return await self.put(f"/address/{address_id}", data)

    # ============ Country Operations ============
    async def list_countries(self, **params) -> dict:
        return await self.get("/country", params=params)

    # ============ Timesheet Operations ============
    async def list_timesheet_entries(self, **params) -> dict:
        return await self.get("/timesheet/entry", params=params)

    async def create_timesheet_entry(self, data: dict) -> dict:
        return await self.post("/timesheet/entry", data)

    # ============ Activity Operations ============
    async def list_activities(self, **params) -> dict:
        return await self.get("/activity", params=params)

    async def create_activity(self, data: dict) -> dict:
        return await self.post("/activity", data)

    # ============ Salary Operations ============
    async def list_salary_types(self, **params) -> dict:
        return await self.get("/salary/type", params=params)

    async def list_salary_transactions(self, **params) -> dict:
        return await self.get("/salary/transaction", params=params)

    # ============ Bank Operations ============
    async def list_bank_accounts(self, **params) -> dict:
        return await self.get("/bank", params=params)

    async def get_bank_account(self, bank_id: int) -> dict:
        return await self.get(f"/bank/{bank_id}")

    # ============ Payment Type Operations ============
    async def list_outgoing_payment_types(self, **params) -> dict:
        return await self.get("/ledger/paymentTypeOut", params=params)

    # ============ Incoming Invoice Operations ============
    async def list_incoming_invoices(self, **params) -> dict:
        return await self.get("/incomingInvoice/search", params=params)

    async def get_incoming_invoice(self, voucher_id: int) -> dict:
        return await self.get(f"/incomingInvoice/{voucher_id}")

    async def create_incoming_invoice(self, data: dict) -> dict:
        return await self.post("/incomingInvoice", data)
