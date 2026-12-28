import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse,JSONResponse
from pydantic import BaseModel, Field
from app_logging import setup_logging
from basic_rag_pipeline import rag_pipeline_stream,qdrant
from agentic_rag_pipeline import agentic_pipeline_stream
from typing import Literal
import logging
from guardrails import is_prompt_injection,with_disclaimer
from cache import redis_client
from phoenix.otel import register

setup_logging()
tracer_provider = register(project_name="legal-rag",endpoint="http://127.0.0.1:6006/v1/traces",batch=True,auto_instrument=True)
logger = logging.getLogger("legal_rag.api")

app = FastAPI(
    title="Legal RAG API",
    description="Get responses for your legal queries from this RAG application",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=500,
        description="Legal question (1 to 500 characters)",
    )
    route: Literal["basic", "agentic"] = "basic"

@app.get("/health", tags=["Health"])
def health():
    """Check the API, Qdrant and Redis."""
    qdrant_status = "ok"
    try:
        qdrant.get_collections()
    except Exception as e:
        qdrant_status = "down"
        logger.warning("health_check_failed", extra={"fields": {"service": "qdrant", "error": str(e)}})

    redis_status = "ok"
    
    try:
        redis_client.ping()
    except Exception as e:
        redis_status = "down"
        logger.warning("health_check_failed", extra={"fields": {"service": "redis", "error": str(e)}})

    if qdrant_status == "down":
        code = 503
        status="down"
    elif redis_status == "down":
        code = 200
        status = "degraded"
    else:
        status = "ok"
        code = 200

    return JSONResponse(
    status_code=code,
    content={"status": status, "qdrant": qdrant_status, "redis": redis_status},
    )

@app.post("/query", tags=["Query"], summary="Ask your legal queries")
def query(request: QueryRequest):
    """
    Ask Legal queries.
    Basic streams the answer as it is written.
    Agentic streams progress, then the final answer once it is checked.
    """
    request_id = uuid.uuid4().hex

    if is_prompt_injection(request.question):
        logger.warning("prompt_injection_blocked", extra={"fields": {"request_id": request_id, "route": request.route}})
        raise HTTPException(status_code=400, detail="This question can't be processed. Please ask a legal question.")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    stream = (
        rag_pipeline_stream(request.question, True, request_id)
        if request.route == "basic"
        else agentic_pipeline_stream(request.question, True, request_id)
    )

    return StreamingResponse(
        with_disclaimer(stream),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Request-ID": request_id,
        },
    )