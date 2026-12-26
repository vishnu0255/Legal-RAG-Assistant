import csv
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from openai import OpenAI
from qdrant_client import QdrantClient, models

from eval_metrics import score_sources

load_dotenv()

COLLECTION = "legal_baseline"
MODEL_NAME = "text-embedding-3-small"
SPARSE_MODEL = "Qdrant/bm25"
TOP_K = 30
HYBRID_K = 10
K_VAL = 60  # Standard RRF constant
FILE_PATH = Path("eval_mrr_topk.json")
CSV_FILE = "basic_rag_eval_metrics.csv"

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY not found - add it to your .env file or set it in the environment")

openai_client = OpenAI()
encoder_bge = TextCrossEncoder(model_name="BAAI/bge-reranker-base")
encoder_jina = TextCrossEncoder(model_name="jinaai/jina-reranker-v1-tiny-en")
bm25 = SparseTextEmbedding(model_name=SPARSE_MODEL)
qdrant = QdrantClient(host="127.0.0.1", port=6333)

def load_data(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)

def calc_topk(
    question: str,
    doc_id,
    chapter,
    paragraphs: list,
    page_numbers: list,
    title: str,
    points: list,
):
    print(f"\n{title}")

    score = score_sources(
        doc_id, page_numbers, [p if isinstance(p, dict) else p.payload for p in points]
    )
    if score is None:  # Skip out-of-scope questions (Q10, Q20, Q29, Q30)
        return None

    print(
        f"{'Hit at rank ' + str(score['first_rank']) if score['hit'] else 'Miss'} | Top@K: {score['hit']}"
        f" | MRR: {score['mrr']:.4f} | Recall: {score['recall']:.4f} ({score['found']}/{score['total']})"
    )
    return score["hit"], score["mrr"], score["recall"], score["first_rank"]

def RRF_fetch(dense_hits: list, sparse_hits: list) -> list[dict]:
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

    sorted_ranks = sorted(ranks.items(), key=lambda x: x[1], reverse=True)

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
    
def rerank_fetch(question: str, points: list, reranker_model: TextCrossEncoder) -> list[dict]:
    if not points:
        return []
    documents = [i["text"] for i in points]
    scores = list(reranker_model.rerank(question, documents))
    ranking = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    return [
        {
            "score": score,
            "doc_id": points[idx]["doc_id"],
            "page": points[idx]["page"],
            "chunk_index": points[idx]["chunk_index"],
            "text": points[idx]["text"],
        }
        for idx, score in ranking
    ]

def log_stage_to_csv(
    question: str,
    stage: str,
    mrr: float,
    topk: float,
    recall: float,
    hit_rank=None,
    latency_ms: float = 0.0,
):
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "question",
                "stage",
                "hit_rank",
                "mrr",
                "topk",
                "recall",
                "latency_ms",
            ])

        writer.writerow([
            question,
            stage,
            hit_rank if hit_rank is not None else "MISS",
            round(mrr, 4),
            round(topk, 4),
            round(recall, 4),
            round(latency_ms, 1),
        ])


def record_stage(
    scores: dict,
    question: str,
    doc_id,
    chapter,
    paragraphs: list,
    page_numbers: list,
    stage: str,
    hits: list,
    latency_ms: float,
):
    res = calc_topk(question, doc_id, chapter, paragraphs, page_numbers, stage, hits)
    if res is not None:
        top_k, mrr, recall, rank = res
        k_label = TOP_K if stage in ("DENSE", "SPARSE") else (HYBRID_K or TOP_K)
        scores[stage]["topk"].append(top_k)
        scores[stage]["mrr"].append(mrr)
        scores[stage]["recall"].append(recall)
        scores[stage]["latency"].append(latency_ms)
        log_stage_to_csv(question, f"{stage}@{k_label}", mrr, top_k, recall, rank, latency_ms)

def main():
    if os.path.exists(CSV_FILE):
        os.remove(CSV_FILE)

    data = load_data(FILE_PATH)
    print(f"Loaded {len(data)} questions from {FILE_PATH}")
    total = len(data)

    scores = {
        "DENSE": {"topk": [], "mrr": [], "recall": [], "latency": []},
        "SPARSE": {"topk": [], "mrr": [], "recall": [], "latency": []},
        "HYBRID": {"topk": [], "mrr": [], "recall": [], "latency": []},
        "RERANK_BGE": {"topk": [], "mrr": [], "recall": [], "latency": []},
        "RERANK_JINA": {"topk": [], "mrr": [], "recall": [], "latency": []},
    }
    for i, q in enumerate(data, start=1):
        start_time = time.time()
        question = q["question"]
        doc_id = q["document_id"]
        chapter = q["chapter"]
        paragraphs = q["paragraphs"]
        page_numbers = q["page_numbers"]

        print(f"\n[{i}/{total}] Running: {question}")

        if not doc_id:
            print("Out-of-scope question -> Skipping retrieval average calculation.")
            log_stage_to_csv(question, "OUT_OF_SCOPE", 0.0, 0, 0.0, hit_rank="N/A", latency_ms=0.0)
            continue

        try:
            # --- 1. DENSE ---
            t0 = time.time()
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
            dense_ms = (time.time() - t0) * 1000
            record_stage(scores, question, doc_id, chapter, paragraphs, page_numbers, "DENSE", dense_hits, dense_ms)

            # --- 2. SPARSE ---
            t0 = time.time()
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
            sparse_ms = (time.time() - t0) * 1000
            record_stage(scores, question, doc_id, chapter, paragraphs, page_numbers, "SPARSE", sparse_hits, sparse_ms)

            # --- 3. HYBRID ---
            t0 = time.time()
            hybrid_hits = RRF_fetch(dense_hits, sparse_hits)
            if HYBRID_K != 0:
                hybrid_hits = hybrid_hits[:HYBRID_K]
            hybrid_ms = (time.time() - t0) * 1000
            record_stage(scores, question, doc_id, chapter, paragraphs, page_numbers, "HYBRID", hybrid_hits, hybrid_ms)

            # --- 4. RERANKER (BGE-Base) ---
            t0 = time.time()
            bge_hits = rerank_fetch(question, hybrid_hits, encoder_bge)
            bge_ms = (time.time() - t0) * 1000
            record_stage(scores, question, doc_id, chapter, paragraphs, page_numbers, "RERANK_BGE", bge_hits, bge_ms)

            # --- 5. RERANKER (Jina-Tiny) ---
            t0 = time.time()
            jina_hits = rerank_fetch(question, hybrid_hits, encoder_jina)
            jina_ms = (time.time() - t0) * 1000
            record_stage(scores, question, doc_id, chapter, paragraphs, page_numbers, "RERANK_JINA", jina_hits, jina_ms)

            elapsed = round(time.time() - start_time, 2)
            print(f"Done in {elapsed}s")

        except Exception as e:
            print(f"ERROR on question {i}: {e}\n")

    # --- FINAL BENCHMARK SUMMARY ---
    print("\n=== FINAL BENCHMARK SUMMARY ===")
    for stage, vals in scores.items():
        if vals["topk"]:
            k_label = TOP_K if stage in ("DENSE", "SPARSE") else (HYBRID_K or TOP_K)
            avg_topk = sum(vals["topk"]) / len(vals["topk"])
            avg_mrr = sum(vals["mrr"]) / len(vals["mrr"])
            avg_recall = sum(vals["recall"]) / len(vals["recall"])
            avg_ms = sum(vals["latency"]) / len(vals["latency"])
            print(f"{stage:11s} | Top@{k_label:<2d}: {avg_topk:.4f} | MRR@{k_label:<2d}: {avg_mrr:.4f} | Recall@{k_label:<2d}: {avg_recall:.4f} | Avg Latency: {avg_ms:.1f} ms")
            log_stage_to_csv("OVERALL_AVERAGE", f"{stage}@{k_label}", avg_mrr, avg_topk, avg_recall, hit_rank="AVG", latency_ms=avg_ms)


if __name__ == "__main__":
    main()