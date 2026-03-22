"""
Smart Caching - Cache common lookups to reduce API calls.
"""

import logging
from typing import Optional, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TripletexCache:
    """Cache for common Tripletex data."""

    # Company context
    employee_id: Optional[int] = None
    company_id: Optional[int] = None

    # Account IDs by number
    accounts: dict[int, int] = field(default_factory=dict)  # number -> id

    # Common account shortcuts
    account_1920: Optional[int] = None  # Bank
    account_2400: Optional[int] = None  # Supplier
    account_2710: Optional[int] = None  # Input VAT
    account_3000: Optional[int] = None  # Sales revenue
    account_4300: Optional[int] = None  # Subcontractor costs
    account_5000: Optional[int] = None  # Salary
    account_7000: Optional[int] = None  # Other costs

    # VAT types
    vat_types: dict[int, dict] = field(default_factory=dict)  # rate -> {id, name}

    # Payment types
    incoming_payment_type_id: Optional[int] = None
    outgoing_payment_type_id: Optional[int] = None

    # Entities cache
    departments: dict[str, int] = field(default_factory=dict)  # name -> id
    employees: dict[str, int] = field(default_factory=dict)  # email -> id
    customers: dict[str, int] = field(default_factory=dict)  # org_no -> id
    suppliers: dict[str, int] = field(default_factory=dict)  # org_no -> id
    products: dict[str, int] = field(default_factory=dict)  # name -> id
    projects: dict[str, int] = field(default_factory=dict)  # name -> id
    activities: dict[int, int] = field(default_factory=dict)  # project_id -> activity_id

    # Initialized flag
    _initialized: bool = False

    async def initialize(self, client) -> None:
        """Initialize cache with common data."""
        if self._initialized:
            return

        logger.info("Initializing cache...")

        try:
            # Get company context
            who = await client.get_company_info()
            self.employee_id = who.get("value", {}).get("employee", {}).get("id")
            self.company_id = who.get("value", {}).get("company", {}).get("id")

            # Get common accounts
            for number in [1920, 2400, 2710, 3000, 4300, 5000, 7000]:
                try:
                    result = await client.list_accounts(number=str(number))
                    values = result.get("values", [])
                    if values:
                        account_id = values[0]["id"]
                        self.accounts[number] = account_id
                        setattr(self, f"account_{number}", account_id)
                except Exception as e:
                    logger.warning(f"Could not cache account {number}: {e}")

            # Get payment types
            try:
                result = await client.list_payment_types()
                for pt in result.get("values", []):
                    if pt.get("isIncomingPayment"):
                        self.incoming_payment_type_id = pt["id"]
                        break
            except Exception as e:
                logger.warning(f"Could not cache payment types: {e}")

            # Get VAT types
            try:
                result = await client.list_vat_types()
                for vt in result.get("values", []):
                    rate = vt.get("percentage", 0)
                    # Store with both int and float keys for flexible lookup
                    self.vat_types[int(rate)] = {"id": vt["id"], "name": vt.get("name", "")}
                    self.vat_types[float(rate)] = {"id": vt["id"], "name": vt.get("name", "")}
                logger.info(f"Cached {len(result.get('values', []))} VAT types, 25% id={self.vat_types.get(25, {}).get('id')}")
            except Exception as e:
                logger.warning(f"Could not cache VAT types: {e}")

            # Setup bank account for invoicing
            await self._setup_bank_account(client)

            self._initialized = True
            logger.info(f"Cache initialized: employee={self.employee_id}, company={self.company_id}, accounts={len(self.accounts)}")

        except Exception as e:
            logger.error(f"Cache initialization failed: {e}")

    async def _setup_bank_account(self, client) -> None:
        """Setup bank account number for invoicing."""
        if not self.account_1920:
            return

        try:
            result = await client.get_account(self.account_1920)
            account = result.get("value", {})
            if not account.get("bankAccountNumber"):
                await client.update_account(self.account_1920, {
                    "id": self.account_1920,
                    "version": account.get("version", 0),
                    "bankAccountNumber": "97104133219"
                })
                logger.info("Bank account number configured")
        except Exception as e:
            logger.warning(f"Could not setup bank account: {e}")

    def get_account_id(self, number: int) -> Optional[int]:
        """Get cached account ID by number."""
        return self.accounts.get(number)

    def get_vat_type(self, rate: int = 25) -> Optional[dict]:
        """Get VAT type by rate."""
        return self.vat_types.get(rate)

    async def get_or_create_customer(self, client, name: str, org_no: str = None) -> int:
        """Get or create customer, using cache."""
        cache_key = org_no or name

        if cache_key in self.customers:
            return self.customers[cache_key]

        # Try to find existing
        params = {"organizationNumber": org_no} if org_no else {"name": name}
        result = await client.list_customers(**params)
        values = result.get("values", [])

        if values:
            customer_id = values[0]["id"]
            self.customers[cache_key] = customer_id
            return customer_id

        # Create new
        data = {"name": name, "isCustomer": True}
        if org_no:
            data["organizationNumber"] = org_no

        result = await client.create_customer(data)
        customer_id = result.get("value", {}).get("id")
        if customer_id:
            self.customers[cache_key] = customer_id

        return customer_id

    async def get_or_create_supplier(self, client, name: str, org_no: str = None) -> int:
        """Get or create supplier, using cache."""
        cache_key = org_no or name

        if cache_key in self.suppliers:
            return self.suppliers[cache_key]

        # Try to find existing
        params = {"organizationNumber": org_no} if org_no else {"name": name}
        result = await client.list_suppliers(**params)
        values = result.get("values", [])

        if values:
            supplier_id = values[0]["id"]
            self.suppliers[cache_key] = supplier_id
            return supplier_id

        # Create new
        data = {"name": name, "isSupplier": True}
        if org_no:
            data["organizationNumber"] = org_no

        result = await client.create_supplier(data)
        supplier_id = result.get("value", {}).get("id")
        if supplier_id:
            self.suppliers[cache_key] = supplier_id

        return supplier_id

    async def get_employee_by_email(self, client, email: str) -> Optional[int]:
        """Get employee ID by email."""
        if email in self.employees:
            return self.employees[email]

        result = await client.list_employees(email=email)
        values = result.get("values", [])

        if values:
            emp_id = values[0]["id"]
            self.employees[email] = emp_id
            return emp_id

        return None

    async def get_or_create_product(self, client, name: str, price: float = 0) -> int:
        """Get or create product."""
        if name in self.products:
            return self.products[name]

        result = await client.list_products(name=name)
        values = result.get("values", [])

        if values:
            product_id = values[0]["id"]
            self.products[name] = product_id
            return product_id

        # Get VAT type - try 25, then 25.0, then first available
        vat_type_id = None
        if 25 in self.vat_types:
            vat_type_id = self.vat_types[25].get("id")
        elif 25.0 in self.vat_types:
            vat_type_id = self.vat_types[25.0].get("id")
        elif self.vat_types:
            # Use first available VAT type
            vat_type_id = list(self.vat_types.values())[0].get("id")

        # Create new product
        product_data = {
            "name": name,
            "priceExcludingVatCurrency": price,
            "priceIncludingVatCurrency": price * 1.25
        }
        if vat_type_id:
            product_data["vatType"] = {"id": vat_type_id}

        result = await client.create_product(product_data)
        product_id = result.get("value", {}).get("id")
        if product_id:
            self.products[name] = product_id

        return product_id
