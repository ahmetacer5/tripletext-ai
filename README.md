# Tripletex AI Accounting Agent

AI agent for the NM i AI 2026 competition - Tripletex challenge.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set your Anthropic API key
export ANTHROPIC_API_KEY=your_key_here

# Run locally
uvicorn src.main:app --reload --port 8080
```

## Deploy to Cloud Run

```bash
gcloud run deploy tripletex-agent \
  --source . \
  --region europe-north1 \
  --allow-unauthenticated \
  --set-env-vars="ANTHROPIC_API_KEY=your_key" \
  --memory=2Gi \
  --min-instances=1
```

## API Endpoint

The agent exposes a `/solve` endpoint:

```bash
curl -X POST http://localhost:8080/solve \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Create a new employee named John Doe with email john@example.com",
    "base_url": "https://your-sandbox.tripletex.dev/v2",
    "session_token": "your_session_token"
  }'
```

## Task Categories

- **Employees**: Create, update employee records
- **Customers & Products**: Manage customer database and products
- **Invoicing**: Create orders and generate invoices
- **Travel Expenses**: Register travel costs and allowances
- **Projects**: Create and manage projects
- **Corrections**: Post journal entries
- **Departments**: Manage organizational units
