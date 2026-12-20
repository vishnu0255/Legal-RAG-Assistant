from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from basic_rag_pipeline import rag_pipeline_stream

app = FastAPI(
    title="Legal RAG API",
    description="Get responses for your legal queries from this RAG application",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    question: str

@app.get("/health", tags=["Health"])
def health():
    """Check if the API is running."""
    return {"status": "ok"}

@app.post("/query", tags=["Query"], summary="Ask your legal queries")
def query(request: QueryRequest):
    """
    Ask Legal queries.
    The pipeline will stream the answer in real time.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    return StreamingResponse(
        rag_pipeline_stream(request.question,True),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )
