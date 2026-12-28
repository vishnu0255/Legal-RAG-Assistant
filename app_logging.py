"""Shared by all routes: JSON logging and safe error messages."""
import json
import logging
import sys
from datetime import datetime, timezone
import os
from openai import RateLimitError
from qdrant_client.http.exceptions import ResponseHandlingException

LOG_DIR = "logs/"
LOG_FILE = "app.log"

class LLMHTTPError(RuntimeError):
    """The chat API returned a non-200 status. Keeps the status so we can pick the right message."""

    def __init__(self, status_code: int, body: str):
        super().__init__(f"Chat Error | Status: {status_code} | Body: '{body}'")
        self.status_code = status_code


class JsonFormatter(logging.Formatter):
    """One JSON object per log line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)

def setup_logging() -> None:
    """Call once when the app starts."""
    logger = logging.getLogger("legal_rag")
    if logger.handlers:
        return
    
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)

    file_handler = logging.FileHandler(os.path.join(LOG_DIR,LOG_FILE),mode="a",encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    logger.addHandler(file_handler )
    console_handler  = logging.StreamHandler(sys.stderr)
    console_handler .setFormatter(JsonFormatter())
    logger.addHandler(console_handler )
    logger.setLevel(logging.INFO)
    logger.propagate = False
    
def get_custom_message(error: Exception) -> str:
    """What the user sees. The real error goes only to the log."""
    if isinstance(error, ResponseHandlingException):
        return "Search is unavailable right now. Please try again later."

    if isinstance(error, RateLimitError) or (isinstance(error, LLMHTTPError) and error.status_code == 429):
        return "AI is busy right now. Please wait a moment."

    return "Something went wrong. Please try again."

