# Legal RAG Assistant
Legal RAG Assistant is an end-to-end legal Retrieval-Augmented Generation (RAG) system centered on 5 Indian legal documents (CGST Act, Indian Contract Act, GeM terms, 2 Supreme Court judgments). It retrieves with dense + BM25 hybrid search (RRF) and answers questions using only the retrieved passages, with numbered citations to the sources.

Stack: Python, Qdrant, OpenAI (gpt-4o-mini), Docker, Redis, BM25 (fastembed), FastAPI, LangGraph (in progress)

# Features
  - **Chunking:** page-by-page recursive splitting, 512 tokens
  - **Dense retrieval:** text-embedding-3-small in Qdrant
  - **Sparse retrieval:** BM25
  - **Hybrid fusion:** Reciprocal Rank Fusion
  - **Grounded answers with citations:** short source ids, every citation checked against the retrieved sources; the final answer maps ids to readable [Doc, Page, Chunk] citations
  - **Refusal handling:** "Answer not found." for out-of-scope questions, with a code-level check
  - **Streaming answers** (SSE): sources, timing, tokens, then a final answer event
  - **Evaluation harness:** 30 questions with gold pages (all scored), hit@10 and MRR script, manual answer scoring
  - **Redis answer cache:** versioned cache key (prompt version, model and retrieval settings), 1-day expiry, switched on or off with `CACHE_ENABLED`; evaluation runs always skip the cache
  - **FastAPI:** `/query` streams answers from the same pipeline the evaluation uses
  - **Agentic RAG (in progress):** LangGraph with query rewriting, decomposition, self-check and a circuit breaker

# System Architecture
The system has three layers:

- **Offline ingestion:** PDF → PyMuPDF extraction & cleaning → 512-token chunks → dense + BM25 vectors → Qdrant
- **Online query pipeline:** Question → Redis cache check → Dense + BM25 search (30 each) → RRF (top 10) → gpt-4o-mini → Answer with [S1] citations → readable final answer (cached)
- **Offline evaluation:** 30 questions with gold pages → hit@10 / MRR script → generation run (same pipeline as the API, cache off) → manual scoring

**Planned:** agentic route (LangGraph), telemetry

## Results

Evaluated on 30 questions: 26 in scope (6 of them need two documents) and 4 out of scope.

| Metric | Value |
|---|---|
| Hit@10 – any gold page in top 10 (in-scope) | 25/26 (96%) |
| MRR (hybrid@10) | 0.742 |
| Cross-document questions with both sources in top 10 | 1/6 (17%) |
| Retrieval fully successful (strict) | 19/30 (63%) |
| Retrieval at least partly on gold (in-scope) | 24/26 (92%) |
| Generation fully correct (strict) | 16/30 (53%) |
| Generation fully or partly correct | 28/30 (93%) |
| Out-of-scope questions correctly refused | 4/4 |
| Answers with unsupported claims (checked on the first 20 questions) | 1/20 |

"Strict" means all required content is present. Hit@10 counts any gold page in the top 10, so it is more lenient.

**Key findings**
- Hit@10 hides a cross-document gap: it is 96% overall, but only 1 of 6 cross-document questions had both sources in the top 10. In the other 5, the judgment was retrieved and the Act was not.
- This affects the answers, not just the citations: one answer quoted the original wording of Section 74 of the Contract Act from a judgment instead of the current wording in the Act. Query decomposition is being built to address this.
- Most partial answers come from list-type, comparison or cross-document questions where the top 10 chunks do not hold the whole answer.
- Wording matters: "blocked" misses a statute that says "shall not be available"; a hand-written rewrite of another failed question retrieves the gold page at rank 1.

# Design decisions
- PyMuPDF over pypdf: about 2 broken words vs about 130 on the Contract Act.
- Hybrid over dense-only: BM25 matches exact legal terms and section numbers, dense search matches meaning; RRF combines both rankings without score tuning. MRR on the 26 in-scope questions: hybrid 0.742, dense 0.719, BM25 0.676.
- No reranker: BGE-base and Jina-tiny were tested on the 26 in-scope questions. Reranking the hybrid top 10, BGE raised MRR from 0.742 to 0.797 but left hit@10 unchanged and added about 25 s per query on CPU; Jina lowered MRR to 0.732 and added about 4 s. Reranking the top 30 candidates did not beat hybrid with either model. The ranking gain was not worth the latency.

# Known limitations
- Page-level gold is lenient: it can give credit when the right page is retrieved but the needed chunk is not.
- Fixed-size chunks split lists and rules across chunks; the list often sits in the next chunk.
- When a judgment quotes an Act, the judgment's chunks can crowd out the Act itself, and the judgment may quote wording that has since been amended.
- gpt-4o-mini does not reliably follow some rules (qualifiers such as "solely", choosing between similar provisions).
- Ambiguous questions need rewriting; a prompt cannot guess the intended meaning.
- Small eval set: scored manually by one person, so the numbers are indicative, not statistically strong.

# Future improvements
- Agentic route: query rewriting, decomposition, self-check node and circuit breaker (in progress)
- Neighbour-chunk expansion and structure-aware chunking with section metadata
- Testing a stronger model on the hardest questions
- LLM-as-judge scoring, so each change is measured quickly

# Project structure

| File | Purpose |
|---|---|
| `extract_text.py` | Extracts and cleans text from the PDFs, page by page (PyMuPDF) |
| `chunk_documents.py` | Splits pages into 512-token chunks |
| `load_to_qdrant.py` | Embeds the chunks (dense + BM25) and loads them into Qdrant |
| `eval_calc_mrr_topk.py` | Retrieval evaluation: hit@10 and MRR for dense, sparse, hybrid and two rerankers |
| `basic_rag_pipeline.py` | Hybrid retrieval + answer generation with citations, cache check; also runs the generation evaluation |
| `cache.py` | Redis answer cache (versioned keys) |
| `main.py` | FastAPI app: `/query` (streaming answers) and `/health` |
| `eval_mrr_topk.json` | 30 evaluation questions with gold pages |
| `docker-compose.yml` | Qdrant and Redis |

# How to run

**Requirements:** Python 3.10+, Docker, an OpenAI API key

1. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env`, add your `OPENAI_API_KEY`, and set `CACHE_ENABLED=True` to use the Redis cache.
3. Start Qdrant and Redis:
   ```
   docker compose up -d
   ```
4. Save the source PDFs in `documents/raw_pdfs/` with the file names listed in **Documents** (extracted text is written to `documents/extracted/`).
5. Run the ingestion scripts in order:
   ```
   python extract_text.py pymupdf
   python chunk_documents.py
   python load_to_qdrant.py
   ```
6. Run the evaluation (uses `eval_mrr_topk.json`):
   ```
   python eval_calc_mrr_topk.py   # hit@10 and MRR for dense, sparse, hybrid, rerankers
   python basic_rag_pipeline.py   # answers for manual review (cache off)
   ```
7. Start the API and open http://127.0.0.1:8000/docs to try it:
   ```
   uvicorn main:app --reload
   ```

# Documents

The PDFs are not included in the repo. Download them from the official sources below and save them under these names; the file name becomes the document id used in `eval_mrr_topk.json`:

| Document | Save as | Source |
|---|---|---|
| Central Goods and Services Tax Act, 2017 (as on 11 June 2026) | `CGST-act.pdf` | [cgstap.gov.in](https://cgstap.gov.in/docs/common/The%20CGST%20Act%202017.pdf) |
| Indian Contract Act, 1872 | `contract-act.pdf` | [indiacode.gov.in](https://indiacode.gov.in/items/0e782442-f035-4d53-aace-81b1552a8cf2) |
| GeM General Terms and Conditions | `GeM-Contract.pdf` | [gem.gov.in](https://assets-bg.gem.gov.in/resources/upload/shared_doc/gtc/GeM-GTC-40-1741175351.pdf) |
| Kailash Nath Associates vs Delhi Development Authority (9 January 2015) | `M_S_Kailash_Nath_Associates_vs_Delhi_Development_Authority_Anr_on_9_January_2015.pdf` | [indiankanoon.org](https://indiankanoon.org/doc/70828540/) |
| Chief Commissioner of CGST v. Safari Retreats Pvt. Ltd. (Supreme Court, 3 October 2024) | `tax_credit_judgement.pdf` | [sci.gov.in](https://api.sci.gov.in/supremecourt/2019/37367/37367_2019_6_1501_56233_Judgement_03-Oct-2024.pdf) |
