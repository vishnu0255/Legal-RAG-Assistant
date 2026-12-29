from dotenv import load_dotenv
import os

load_dotenv()

COLLECTION = "legal_baseline"
MODEL_NAME = "text-embedding-3-small"
SPARSE_MODEL = "Qdrant/bm25"
TOP_K = 30
HYBRID_K = 10
K_VAL = 60
LLM_MODEL = "gpt-4o-mini"
LLM_TIMEOUT_SEC = 15.0
CACHE_TTL_SEC = 86400
CACHE_ENABLED = os.environ.get("CACHE_ENABLED")

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY not found - add it to your .env file or set it in the environment")

