"""Run the agentic route on the eval questions, save the full output and score retrieval.

python eval_agentic_30q.py          -> all 30 questions
python eval_agentic_30q.py 14 23    -> only these question numbers (quick test)

The graph is called directly, so the cache is never used.
"""
import csv
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from agentic_rag_pipeline import app
from app_logging import setup_logging
from eval_metrics import score_sources

EVAL_FILE = Path("eval_mrr_topk.json")
CSV_FILE = Path("agentic_generation_30Q.csv")        # one row per question, for judging
JSON_FILE = Path("agentic_generation_30Q.json")      # the same run with the full chunk text

COLUMNS = [
    "question_number", "question", "expected_doc", "expected_paragraphs", "expected_pages",
    "needs_rewrite", "rewritten_query", "needs_decomposition", "sub_queries", "retrieved_sources",
    "hit_at_10", "mrr", "recall_at_10", "gold_pages_found", "first_hit_rank",
    "answer", "answer_raw", "coverage", "missing_parts", "problem", "feedback",
    "retry_count", "decision", "breaker_rule", "total_time_sec", "error",
]


def keep_old_file(path: Path) -> None:
    """Rename an earlier result instead of deleting it."""
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path.rename(path.with_name(f"{path.stem}_{stamp}{path.suffix}"))


def build_row(item: dict, state: dict, score: dict | None, total_sec: float, error: str) -> dict:
    # .get() everywhere: some fields are missing if a call failed early
    row = {
        "question_number": item["question_number"],
        "question": item["question"],
        "expected_doc": item["document_id"] or "OUT_OF_SCOPE",
        "expected_paragraphs": item["paragraphs"],
        "expected_pages": item["page_numbers"],
        "sub_queries": " | ".join(
            f"[{sq['document'] or 'all'}] {sq['query']}" for sq in state.get("sub_queries", [])
        ),
        "retrieved_sources": " | ".join(
            f"{s['id']}={s['doc_id']} (p.{s['page']}, c.{s['chunk_index']})" for s in state.get("sources", [])
        ),
        "missing_parts": "; ".join(state.get("missing_parts") or []),
        "total_time_sec": total_sec,
        "error": error,
    }
    for field in ("needs_rewrite", "rewritten_query", "needs_decomposition", "answer", "answer_raw",
                  "coverage", "problem", "feedback", "retry_count", "decision", "breaker_rule"):
        row[field] = state.get(field, "")

    if score:
        row["hit_at_10"] = score["hit"]
        row["mrr"] = round(score["mrr"], 4)
        row["recall_at_10"] = round(score["recall"], 4)
        row["gold_pages_found"] = f"{score['found']} of {score['total']}"
        row["first_hit_rank"] = score["first_rank"] or "MISS"
    return row


def print_summary(rows: list[dict], scores: list[dict]) -> None:
    ok = [r for r in rows if not r["error"]]
    print("\n=== AGENTIC SUMMARY ===")
    if scores:
        n = len(scores)
        print(f"Retrieval, {n} in-scope questions | "
              f"Hit@10: {sum(s['hit'] for s in scores) / n:.4f} | "
              f"MRR@10: {sum(s['mrr'] for s in scores) / n:.4f} | "
              f"Recall@10: {sum(s['recall'] for s in scores) / n:.4f}")
    if ok:
        times = [r["total_time_sec"] for r in ok]
        print(f"Total time | median: {statistics.median(times):.1f} s | min: {min(times):.1f} s | max: {max(times):.1f} s")
        print("Decisions:", dict(Counter(r["decision"] for r in ok)))
        print("Breaker rules:", dict(Counter(r["breaker_rule"] for r in ok)))
        print("Retried:", [r["question_number"] for r in ok if r["retry_count"]] or "none")
    print("Errors:", [r["question_number"] for r in rows if r["error"]] or "none")


def main():
    with EVAL_FILE.open(encoding="utf-8") as f:
        questions = json.load(f)

    wanted = {int(n) for n in sys.argv[1:]}
    if wanted:
        questions = [q for q in questions if q["question_number"] in wanted]

    keep_old_file(CSV_FILE)
    keep_old_file(JSON_FILE)

    rows, scores, full = [], [], []

    # utf-8-sig so Excel shows quotes and dashes correctly
    with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()

        for i, item in enumerate(questions, start=1):
            print(f"\n[{i}/{len(questions)}] Q{item['question_number']}: {item['question']}")
            state, error = {}, ""
            start = time.perf_counter()
            try:
                state = app.invoke({"question": item["question"]})
            except Exception as e:  # for example Qdrant is down: record it and go on
                error = f"{type(e).__name__}: {e}"
            total_sec = round(time.perf_counter() - start, 3)

            # A question that errored is left out of the averages, not scored as a miss
            score = None if error else score_sources(item["document_id"], item["page_numbers"], state["sources"])
            if score:
                scores.append(score)

            row = build_row(item, state, score, total_sec, error)
            rows.append(row)
            writer.writerow(row)
            f.flush()  # keep finished questions if the run is stopped

            state.pop("started_at", None)
            full.append({"question_number": item["question_number"], "total_time_sec": total_sec, "error": error, **state})

            if error:
                print(f"ERROR: {error}")
            else:
                gold = f" | gold pages {row['gold_pages_found']}" if score else " | out of scope"
                print(f"{row['decision']} ({row['breaker_rule']}) | retries {row['retry_count']} | {total_sec:.1f} s{gold}")

    JSON_FILE.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(rows, scores)
    print(f"\nSaved {CSV_FILE} and {JSON_FILE}")


if __name__ == "__main__":
    setup_logging()
    main()
