import csv
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from openai import OpenAI
from qdrant_client import QdrantClient, models
from cache import create_response_cache_key, get_cache, set_cache
from app_logging import LLMHTTPError, get_custom_message, setup_logging

load_dotenv()

logger = logging.getLogger("legal_rag.basic")

COLLECTION = "legal_baseline"
MODEL_NAME = "text-embedding-3-small"
SPARSE_MODEL = "Qdrant/bm25"
LLM_MODEL = "gpt-4o-mini"
TOP_K = 30
HYBRID_K = 10
K_VAL = 60
LLM_TIMEOUT_SEC = 60.0
EVAL_FILE = Path("eval_mrr_topk.json")
GEN_CSV_FILE = "rag_generation_manual_review_30Q.csv"
GEN_JSON_FILE = "rag_generation_manual_review_30Q.json"  # the same run with the full chunk text
PROMPT_VERSION = 3.1
CACHE_TTL_SEC = 86400
CACHE_VERSION = f"v{PROMPT_VERSION}|{LLM_MODEL}|{TOP_K}|{HYBRID_K}"

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY not found - add it to your .env file or set it in the environment")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
CACHE_ENABLED = os.environ.get("CACHE_ENABLED")
openai_client = OpenAI()
bm25 = SparseTextEmbedding(model_name=SPARSE_MODEL)
qdrant = QdrantClient(host="127.0.0.1", port=6333)

# Module-level (not indented) so the prompt has no stray leading spaces.
SYSTEM_INSTRUCTIONS = """You are a precise legal assistant. Answer using ONLY the sources inside the context tags. Each source has an id such as S1, S2.

Rules:
- Use only the context. Do not use outside knowledge or make assumptions.
- End every sentence that states a fact with its citation ids, like [S1] or [S1][S4]. Use only ids that appear in the context. Never write page or chunk numbers, and never invent an id.
- If a source quotes a rule from another document (for example, a judgment quoting an Act), say that it comes from that source.
- No introduction, no conclusion, no summary sentence.
- For list or 'which cases' questions, include every relevant item from all sources; never end on a lead-in like 'namely:' without the items.
- Check all sources before saying "Not covered".

Handling Missing or Partial Information:
1. Full Answer: If the context completely answers the question, provide the full cited answer directly.
2. Partial Answer: If the context answers only part of the question, clearly state and cite the information that IS found, and explicitly state which specific parts of the question are not covered in the provided context  (do not add citations to the missing-information statement). Write the missing parts on a separate line starting with 'Not covered:'. Do this only for partial answers. The 'Not covered:' line must name what is missing; never write 'Not covered:' on its own.
3. Not Found: If NONE of the question can be answered from the context, respond with the exact phrase: "Answer not found." (do not include citations).This takes priority: if nothing in the context answers the question, use only this phrase.

For a comparison or difference question: if the sources cover both sides, present each side with citations. If one side is missing, put it under 'Not covered:'. Don't add conclusions the sources don't state."""

def RRF_fetch(dense_hits: list, sparse_hits: list, top_k: int = HYBRID_K) -> list[dict]:
    ranks = {}
    payload = {}

    for rank, point in enumerate(dense_hits, start=1):
        p = point.payload
        key = (point.id, p["chunk_index"])
        ranks[key] = 1 / (K_VAL + rank)
        payload[key] = p

    for rank, point in enumerate(sparse_hits, start=1):
        p = point.payload
        key = (point.id, p["chunk_index"])
        ranks[key] = ranks.get(key, 0) + (1 / (K_VAL + rank))
        payload[key] = p

    sorted_ranks = sorted(ranks.items(), key=lambda x: x[1], reverse=True)[:top_k]

    return [
        {
            "score": score,
            "doc_id": payload[key]["doc_id"],
            "page": payload[key]["page"],
            "chunk_index": payload[key]["chunk_index"],
            "text": payload[key]["text"],
        }
        for key, score in sorted_ranks
    ]


def generate_answer_stream(user_question: str, points: list[dict]):
    if not points:
        yield "Answer not found."
        return

    # Short ids (S1..Sn) instead of doc/page/chunk: the model cannot mix up page and chunk.
    context_string = "\n\n".join(
        f'<source id="{pt["id"]}" doc="{pt["doc_id"]}">\n{pt["text"]}\n</source>'
        for pt in points
    )

    user_message = f"<context>\n{context_string}\n</context>\n\nQuestion: {user_question}"

    payload = {
        "model": LLM_MODEL,
        "temperature": 0,
        "stream": True,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": user_message},
        ],
    }

    with openai_client._client.stream(
        "POST",
        "/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json=payload,
        timeout=LLM_TIMEOUT_SEC,
    ) as response:
        if response.status_code != 200:
            error_body = response.read().decode("utf-8", errors="replace")
            raise LLMHTTPError(response.status_code, error_body)

        for line in response.iter_lines():
            if not line or not line.startswith("data: "):
                continue

            data_str = line.removeprefix("data: ")
            if data_str == "[DONE]":
                break

            chunk = json.loads(data_str)
            choices = chunk.get("choices", [])
            if choices:
                token = choices[0].get("delta", {}).get("content")
                if token:
                    yield token


# ---------- citation helpers (used after generation) ----------

# Matches [S3] and also [S1, S2] in case the model groups ids.
CITE_RE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def check_citations(answer: str, n_sources: int):
    """Return (citations_total, citations_invalid, uncited_lines).

    - invalid = an id that does not exist among the retrieved sources
    - uncited_lines = lines of text with no citation (ignores 'Not covered:' and 'Answer not found.')
      This is line-level, so a paragraph with several sentences counts as cited if it has any citation.
    """
    total = 0
    invalid = 0

    for m in CITE_RE.finditer(answer):
        for num in re.findall(r"S(\d+)", m.group(1)):
            total += 1
            if int(num) < 1 or int(num) > n_sources:
                invalid += 1

    uncited = 0
    for line in answer.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("not covered:") or low.rstrip(".") == "answer not found":
            continue
        if not CITE_RE.search(s):
            uncited += 1
    return total, invalid, uncited


def to_display(answer: str, sources_by_id: dict) -> str:
    """Replace [S3] with [Doc: X, Page Y, Chunk Z] so the CSV reads like before."""

    def repl(m):
        parts = []
        for num in re.findall(r"S(\d+)", m.group(1)):
            sid = f"S{num}"
            s = sources_by_id.get(sid)
            if s is None:
                parts.append(f"[INVALID {sid}]")
            else:
                parts.append(f"[Doc: {s['doc_id']}, Page {s['page']}, Chunk {s['chunk_index']}]")
        return "".join(parts)

    return CITE_RE.sub(repl, answer)


def rag_pipeline_stream(question: str,use_cache:bool,request_id: str | None = None):
    sources_by_id = {}
    tokens = []

    request_id = request_id or uuid.uuid4().hex
    pipeline_start = time.perf_counter()
    cache_on = CACHE_ENABLED == "True" and use_cache

    # Filled in as the request runs, written as one log line in "finally"
    log = {
        "request_id": request_id,
        "route": "basic",
        "status": "incomplete",   # stays this way if the user disconnects midway
        "cache": "off",
        "question_chars": len(question),
    }

    try:
        if cache_on:
            cache_key = create_response_cache_key("basic", CACHE_VERSION, question)
            cached = get_cache(cache_key)
            log["cache"] = "miss" if cached is None else "hit"

            if cached is not None:
                log["sources"] = len(cached["sources"])

                yield f"data: {json.dumps({'type': 'sources', 'sources': cached['sources']})}\n\n"
                yield f"data: {json.dumps({'type': 'final_answer', 'content': cached['answer']})}\n\n"
                log["status"] = "ok"
                yield "data: [DONE]\n\n"
                return

        # 1. Dense search
        dense_query = openai_client.embeddings.create(
            model=MODEL_NAME, input=[question]
        ).data[0].embedding

        dense_hits = qdrant.query_points(
            collection_name=COLLECTION,
            query=dense_query,
            using="dense",
            limit=TOP_K,
            with_payload=True,
        ).points

        # 2. Sparse search
        embedding = next(iter(bm25.query_embed(question)))
        sparse_query = models.SparseVector(
            indices=embedding.indices.tolist(), values=embedding.values.tolist()
        )

        sparse_hits = qdrant.query_points(
            collection_name=COLLECTION,
            query=sparse_query,
            using="sparse",
            limit=TOP_K,
            with_payload=True,
        ).points

        # 3. RRF Fusion (frozen at TOP_K=30 -> HYBRID_K=10)
        top_docs = RRF_fetch(dense_hits, sparse_hits, top_k=HYBRID_K)
        for i, pt in enumerate(top_docs, start=1):
            pt["id"] = f"S{i}"
            sources_by_id[pt["id"]] = pt

        retrieval_sec = time.perf_counter() - pipeline_start
        log["sources"] = len(top_docs)
        log["retrieval_sec"] = round(retrieval_sec, 3)

        # Send retrieved source metadata (with ids) and retrieval time before tokens start
        yield f"data: {json.dumps({'type': 'sources', 'sources': top_docs})}\n\n"
        yield f"data: {json.dumps({'type': 'timing', 'retrieval_sec': round(retrieval_sec, 3)})}\n\n"

        # 4. Stream tokens from OpenAI
        gen_start = time.perf_counter()
        first_token_logged = False

        for token in generate_answer_stream(question, top_docs):
            if not first_token_logged:
                log["llm_ttft_sec"] = round(time.perf_counter() - gen_start, 3)
                first_token_logged = True

            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            tokens.append(token)

        raw_answer = "".join(tokens).strip()

        if raw_answer.startswith("Not covered:") and not CITE_RE.search(raw_answer):
            raw_answer = "Answer not found."

        _,n_invalid,_ = check_citations(raw_answer, len(sources_by_id))

        display_answer = to_display(raw_answer, sources_by_id)

        log["generation_sec"] = round(time.perf_counter() - gen_start, 3)
        log["citations_invalid"] = n_invalid

        if n_invalid == 0 and cache_on:
            set_cache(cache_key, {"sources": top_docs, "answer": display_answer}, ttl=CACHE_TTL_SEC)

        yield f"data: {json.dumps({'type': 'final_answer', 'content': display_answer})}\n\n"
        log["status"] = "ok"
        yield "data: [DONE]\n\n"

    except Exception as e:
        log["status"] = "error"
        logger.exception("request_failed", extra={"fields": {"request_id": request_id, "route": "basic"}})
        yield f"data: {json.dumps({'type': 'error', 'detail': get_custom_message(e), 'request_id': request_id})}\n\n"

    finally:
        log["total_sec"] = round(time.perf_counter() - pipeline_start, 3)
        logger.info("request_finished", extra={"fields": log})


def keep_old_file(path: Path) -> None:
    """Rename an earlier result instead of deleting it."""
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path.rename(path.with_name(f"{path.stem}_{stamp}{path.suffix}"))


def run_generation_eval():
    keep_old_file(Path(GEN_CSV_FILE))
    keep_old_file(Path(GEN_JSON_FILE))

    with EVAL_FILE.open(encoding="utf-8") as f:
        questions_data = json.load(f)

    print(f"Running generation eval on {len(questions_data)} questions...\n")

    total_cites = 0
    total_invalid = 0
    total_uncited = 0
    full = []

    # utf-8-sig so Excel shows quotes and dashes correctly
    with open(GEN_CSV_FILE, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "question_number",
            "question",
            "expected_doc",
            "expected_paragraphs",
            "expected_pages",
            "retrieved_sources",
            "generated_answer",
            "generated_answer_raw",
            "citations_total",
            "citations_invalid",
            "uncited_lines",
            "retrieval_sec",
            "ttft_sec",
            "llm_ttft_sec",
            "total_time_sec",
        ])

        for item in questions_data:
            q_num = item["question_number"]
            question = item["question"]
            expected_doc = item["document_id"] or "OUT_OF_SCOPE"
            expected_paras = item["paragraphs"]
            expected_pages = item["page_numbers"]

            print(f"[{q_num}/{len(questions_data)}] Evaluating: {question}")
            t_start = time.perf_counter()
            ttft = None
            retrieval_sec = None
            tokens = []
            sources = []
            sources_by_id = {}
            display_answer = ""

            for event in rag_pipeline_stream(question,False):
                if not event.startswith("data: "):
                    continue

                payload_str = event.removeprefix("data: ").strip()
                if payload_str == "[DONE]":
                    break

                data = json.loads(payload_str)
                if data["type"] == "sources":
                    sources_by_id = {s["id"]: s for s in data["sources"]}
                    sources = [
                        f"{s['id']}={s['doc_id']} (p.{s['page']}, c.{s['chunk_index']})"
                        for s in data["sources"]
                    ]
                elif data["type"] == "timing":
                    retrieval_sec = data["retrieval_sec"]
                elif data["type"] == "token":
                    if ttft is None:
                        ttft = round(time.perf_counter() - t_start, 3)
                    tokens.append(data["content"])
                elif data["type"] == "error":
                    tokens.append(f"ERROR: {data['detail']} (request_id {data['request_id']})")
                elif data["type"] == "final_answer":
                    display_answer = data["content"]

            total_time = round(time.perf_counter() - t_start, 3)
            raw_answer = "".join(tokens).strip()

            n_cites, n_invalid, n_uncited = check_citations(raw_answer, len(sources_by_id))

            total_cites += n_cites
            total_invalid += n_invalid
            total_uncited += n_uncited

            llm_ttft = (
                round(ttft - retrieval_sec, 3)
                if ttft is not None and retrieval_sec is not None
                else 0.0
            )

            writer.writerow([
                q_num,
                question,
                expected_doc,
                expected_paras,
                expected_pages,
                " | ".join(sources),
                display_answer,
                raw_answer,
                n_cites,
                n_invalid,
                n_uncited,
                retrieval_sec if retrieval_sec is not None else 0.0,
                ttft if ttft is not None else 0.0,
                llm_ttft,
                total_time,
            ])
            f.flush()  # keep finished questions if the run is stopped

            full.append({
                "question_number": q_num,
                "question": question,
                "sources": list(sources_by_id.values()),
                "answer_raw": raw_answer,
                "answer": display_answer,
                "total_time_sec": total_time,
            })

    Path(GEN_JSON_FILE).write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")

    valid = total_cites - total_invalid
    pct = (100.0 * valid / total_cites) if total_cites else 0.0
    print(f"\nDone! Saved all {len(questions_data)} answers to {GEN_CSV_FILE} and {GEN_JSON_FILE} for manual review.")
    print(f"Citations: {total_cites} total, {total_invalid} invalid ({pct:.1f}% valid). Uncited lines: {total_uncited}")


if __name__ == "__main__":
    setup_logging()
    run_generation_eval()