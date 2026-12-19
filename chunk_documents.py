"""Step 2: split cleaned page text into chunks (baseline strategy).
"""
import json
import uuid
from pathlib import Path

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

IN_DIR = Path("documents/extracted/pymupdf")
OUT_PATH = Path("documents/chunks/chunks_baseline.jsonl")

STRATEGY = "baseline_recursive_512"  # stored on every chunk so strategies can be compared later
ENCODING = "cl100k_base"             # approximation; use your embedding model's tokenizer if it differs
CHUNK_TOKENS = 512
OVERLAP_TOKENS = 51                  # about 10% of 512


def chunk_document(doc: dict, splitter, enc) -> list:
    chunks = []
    index = 0  # running chunk number across the whole document
    for page in doc["pages"]:
        text = page["clean_text"].strip()
        if not text:
            continue
        for piece in splitter.split_text(text):
            chunks.append(
                {
                    # Deterministic ID: re-running ingestion upserts, never duplicates.
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc['doc_id']}:{STRATEGY}:{index}")),
                    "doc_id": doc["doc_id"],
                    "source_file": doc["source_file"],
                    "page": page["page"],
                    "chunk_index": index,
                    "strategy": STRATEGY,
                    "token_count": len(enc.encode(piece)),
                    "text": piece,
                }
            )
            index += 1
    return chunks


def main():
    files = sorted(IN_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON files found in {IN_DIR.resolve()} - run extract_text.py first")

    enc = tiktoken.get_encoding(ENCODING)
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING,
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=OVERLAP_TOKENS,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for path in files:
            doc = json.loads(path.read_text(encoding="utf-8"))
            chunks = chunk_document(doc, splitter, enc)
            if not chunks:
                print(f"{doc['source_file']}: no chunks (no text?)")
                continue
            for c in chunks:
                out.write(json.dumps(c, ensure_ascii=False) + "\n")
            sizes = [c["token_count"] for c in chunks]
            print(
                f"{doc['source_file']}: {len(chunks)} chunks, "
                f"tokens min/avg/max = {min(sizes)}/{sum(sizes) // len(sizes)}/{max(sizes)}"
            )
            total += len(chunks)
    print(f"Done: {total} chunks -> {OUT_PATH}")


if __name__ == "__main__":
    main()