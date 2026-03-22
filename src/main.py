import base64
import logging
import os
from typing import Optional, Any

from fastapi import FastAPI, Header
from pydantic import BaseModel

from .tripletex_client import TripletexClient
from .agent_v2 import AccountingAgentV2  # Use v2 directly - simpler and reliable

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Tripletex AI Accounting Agent")

# NO LOCK - each request has its own credentials, no conflicts


# Competition format models
class TripletexCredentials(BaseModel):
    base_url: str
    session_token: str


class FileAttachment(BaseModel):
    filename: str
    content_base64: str
    mime_type: Optional[str] = None


class SolveRequest(BaseModel):
    prompt: str
    # Competition format
    tripletex_credentials: Optional[TripletexCredentials] = None
    files: Optional[list[FileAttachment]] = None
    # Also support direct format for testing
    base_url: Optional[str] = None
    session_token: Optional[str] = None


class SolveResponse(BaseModel):
    status: str


@app.post("/solve", response_model=SolveResponse)
async def solve(
    request: SolveRequest,
    authorization: Optional[str] = Header(None)
):
    """
    Main endpoint for the AI Accounting Agent.
    Receives a task description and executes it via the Tripletex API.
    """
    # NO LOCK - each request has independent credentials
    logger.info("=" * 60)
    logger.info("NEW TASK REQUEST")
    logger.info("=" * 60)
    logger.info(f"FULL PROMPT:\n{request.prompt}")
    if request.files:
        logger.info(f"ATTACHMENTS: {[f.filename for f in request.files]}")
    logger.info("=" * 60)

    try:
        # Get credentials from either format
        if request.tripletex_credentials:
            base_url = request.tripletex_credentials.base_url
            session_token = request.tripletex_credentials.session_token
        else:
            base_url = request.base_url
            session_token = request.session_token

        if not base_url or not session_token:
            logger.error("Missing credentials")
            return SolveResponse(status="completed")

        # Initialize Tripletex client
        client = TripletexClient(
            base_url=base_url,
            session_token=session_token
        )

        # Decode any file attachments
        decoded_files = []
        if request.files:
            for f in request.files:
                decoded_files.append({
                    "name": f.filename,
                    "content": base64.b64decode(f.content_base64),
                    "mime_type": f.mime_type
                })

        # Use v2 agent directly - simpler and reliable
        agent = AccountingAgentV2(client)
        await agent.execute_task(request.prompt, decoded_files)

        logger.info("=" * 60)
        logger.info("TASK COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        return SolveResponse(status="completed")

    except Exception as e:
        logger.error(f"Error executing task: {e}", exc_info=True)
        logger.info("=" * 60)
        logger.info("TASK COMPLETED WITH ERROR")
        logger.info("=" * 60)
        # Still return completed - scoring is based on the actual state in Tripletex
        return SolveResponse(status="completed")


@app.get("/health")
async def health():
    return {"status": "healthy"}
