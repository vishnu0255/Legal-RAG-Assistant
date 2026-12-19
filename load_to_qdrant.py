"""Step 3: load the chunks into Qdrant with dense (OpenAI) and sparse (BM25) vectors.
Run this only when the chunks or the collection settings change; use search_qdrant.py to search.

Needs:    Docker running (docker compose up -d) and OPENAI_API_KEY in a .env file (or the environment)
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from openai import OpenAI
from qdrant_client import QdrantClient, models
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

load_dotenv()  # reads OPENAI_API_KEY from a .env file in the project folder

CHUNKS_PATH = Path("documents/chunks/chunks_baseline.jsonl")  # use your own folder
COLLECTION = "legal_baseline"
MODEL_NAME = "text-embedding-3-small"
SPARSE_MODEL = "Qdrant/bm25"   # local keyword model, no API key needed
VECTOR_SIZE = 1536             # must match the dense embedding model
BATCH_SIZE = 64                # chunks per embedding request and per upsert

# doc_id (from the chunk file) -> type of document, stored in every payload
DOC_TYPES = {
    "CGST-act": "statute",
    "contract-act": "statute",
    "GeM-Contract": "contract",
    "tax_credit_judgement": "judgment",
    "M_S_Kailash_Nath_Associates_vs_Delhi_Development_Authority_Anr_on_9_January_2015": "judgment",
}

def load_chunks(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed_texts(client: OpenAI, texts: list):
    """Dense vectors from OpenAI, one per text, in the same order as the texts."""
    response = client.embeddings.create(model=MODEL_NAME, input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]


def to_sparse(embedding) -> models.SparseVector:
    """Convert a fastembed sparse embedding into a Qdrant sparse vector."""
    return models.SparseVector(
        indices=embedding.indices.tolist(),
        values=embedding.values.tolist(),
    )


def create_collection(qdrant: QdrantClient):
    # Recreated on every run, so a rerun never leaves old points behind.
    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config={"dense": models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE)},
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=False),
                modifier=models.Modifier.IDF,  # rare words count for more than common ones
            )
        },
    )


def make_point(chunk: dict, dense_vector: list, sparse_embedding) -> models.PointStruct:
    return models.PointStruct(
        id=chunk["id"],                 # deterministic chunk ID
        vector={                        # both vectors live on the same point
            "dense": dense_vector,
            "sparse": to_sparse(sparse_embedding),
        },
        payload={                       # everything else travels with the vectors
            "doc_id": chunk["doc_id"],
            "doc_type": DOC_TYPES.get(chunk["doc_id"], "unknown"),
            "source_file": chunk["source_file"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
            "strategy": chunk["strategy"],
            "token_count": chunk["token_count"],
            "text": chunk["text"],
        },
    )


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not found - add it to your .env file or set it in the environment")
    chunks = load_chunks(CHUNKS_PATH)
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")
    unknown = {c["doc_id"] for c in chunks} - set(DOC_TYPES)
    if unknown:
        print(f"warning: no doc_type for {sorted(unknown)} (stored as 'unknown')")

    openai_client = OpenAI()  # reads OPENAI_API_KEY from the environment
    bm25 = SparseTextEmbedding(model_name=SPARSE_MODEL)
    qdrant = QdrantClient(host="localhost", port=6333)
    create_collection(qdrant)
    print(f"Created collection '{COLLECTION}' (dense {VECTOR_SIZE} cosine + sparse BM25 with IDF)")

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        dense_vectors = embed_texts(openai_client, texts)
        sparse_embeddings = list(bm25.embed(texts))
        qdrant.upsert(
            collection_name=COLLECTION,
            points=[make_point(c, d, s) for c, d, s in zip(batch, dense_vectors, sparse_embeddings)],
        )
        print(f"  loaded {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    count = qdrant.count(COLLECTION, exact=True).count
    print(f"\nPoints in '{COLLECTION}': {count}")


if __name__ == "__main__":
    main()