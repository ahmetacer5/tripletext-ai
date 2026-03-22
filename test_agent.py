#!/usr/bin/env python3
"""Test script to verify the agent works locally."""

import asyncio
import json
import os
import sys

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tripletex_client import TripletexClient


async def test_api_connection():
    """Test basic API connectivity."""
    base_url = os.getenv("TRIPLETEX_BASE_URL", "https://kkpqfuj-amager.tripletex.dev/v2")
    session_token = os.getenv("TRIPLETEX_SESSION_TOKEN")

    if not session_token:
        print("ERROR: Set TRIPLETEX_SESSION_TOKEN environment variable")
        return False

    client = TripletexClient(base_url, session_token)

    try:
        # Test whoAmI
        print("Testing whoAmI...")
        info = await client.get_company_info()
        print(f"  Company ID: {info['value']['companyId']}")
        print(f"  Employee ID: {info['value']['employeeId']}")

        # Test list employees
        print("\nListing employees...")
        employees = await client.list_employees()
        print(f"  Found {employees['fullResultSize']} employees")

        # Test list departments
        print("\nListing departments...")
        departments = await client.list_departments()
        print(f"  Found {departments['fullResultSize']} departments")

        # Test list customers
        print("\nListing customers...")
        customers = await client.list_customers()
        print(f"  Found {customers['fullResultSize']} customers")

        # Test list products
        print("\nListing products...")
        products = await client.list_products()
        print(f"  Found {products['fullResultSize']} products")

        print("\n✅ All API tests passed!")
        return True

    except Exception as e:
        print(f"\n❌ API test failed: {e}")
        return False
    finally:
        await client.close()


async def test_simple_task():
    """Test a simple task execution."""
    base_url = os.getenv("TRIPLETEX_BASE_URL", "https://kkpqfuj-amager.tripletex.dev/v2")
    session_token = os.getenv("TRIPLETEX_SESSION_TOKEN")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    if not session_token or not anthropic_key:
        print("ERROR: Set TRIPLETEX_SESSION_TOKEN and ANTHROPIC_API_KEY")
        return False

    from src.tripletex_client import TripletexClient
    from src.agent import AccountingAgent

    client = TripletexClient(base_url, session_token)
    agent = AccountingAgent(client)

    try:
        print("Testing agent with a simple task...")
        result = await agent.execute_task(
            "List all departments and tell me how many there are."
        )
        print(f"Agent response: {result}")
        print("\n✅ Agent test passed!")
        return True
    except Exception as e:
        print(f"\n❌ Agent test failed: {e}")
        return False
    finally:
        await client.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test the Tripletex agent")
    parser.add_argument("--api-only", action="store_true", help="Only test API connection")
    args = parser.parse_args()

    async def main():
        success = await test_api_connection()
        if success and not args.api_only:
            await test_simple_task()

    asyncio.run(main())
