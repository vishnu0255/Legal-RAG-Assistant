# Legal RAG Assistant
Legal RAG Assistant is an end-to-end legal Retrieval-Augmented Generation (RAG) system centered on 5 Indian legal documents (CGST Act, Indian Contract Act, GeM terms, 2 Supreme Court judgments). It retrieves with dense + BM25 hybrid search (RRF) and answers questions using only the retrieved passages, with numbered citations to the sources.

Stack: Python, Qdrant, OpenAI (gpt-4o-mini), Docker, Redis, BM25 (fastembed), LangGraph (in progress), FastAPI (being updated)

# Features
  - **Chunking:** page-by-page recursive splitting, 512 tokens
  - **Dense retrieval:** text-embedding-3-small in Qdrant
  - **Sparse retrieval:** BM25
  - **Hybrid fusion:** Reciprocal Rank Fusion
  - **Grounded answers with citations:** short source ids, every citation checked against the retrieved sources
  - **Refusal handling:** "Answer not found." for out-of-scope questions, with a code-level check
  - **Streaming answers** (SSE)
  - **Evaluation harness:** 20 questions with gold pages, hit@10 and MRR script, manual answer scoring
  - **Redis answer cache:** built and measured; being re-integrated (in progress)
  - **FastAPI:** built; being updated to the RAG pipeline
  - **Agentic RAG (in progress):** LangGraph with query rewriting, decomposition, self-check and a circuit breaker

# System Architecture
The system has three layers:

- **Offline ingestion:** PDF → PyMuPDF extraction & cleaning → 512-token chunks → dense + BM25 vectors → Qdrant
- **Online query pipeline:** Question → Dense + BM25 search (30 each) → RRF (top 10) → gpt-4o-mini → Answer with [S1] citations
- **Offline evaluation:** 20 questions with gold pages → hit@10 / MRR script → generation run → manual scoring

**Planned:** agentic route (LangGraph), telemetry

## Results

Evaluated on 20 questions: 18 in scope and 2 out of scope (one out-of-domain, one false premise).

| Metric | Value |
|---|---|
| Hit@10 – any gold page in top 10 (in-scope) | 17/18 |
| MRR (hybrid@10) | 0.787 |
| Retrieval fully successful (strict) | 12/20 (60%) |
| Retrieval at least partly on gold (in-scope) | 16/18 (89%) |
| Generation fully correct (strict) | 9/20 (45%) |
| Generation fully or partly correct | 18/20 (90%) |
| Out-of-scope questions correctly refused | 2/2 |
| Answers with unsupported claims | 1/20 |

"Strict" means all required content is present. Hit@10 counts any gold page in the top 10, so it is more lenient.

**Key findings**
- Only 1 of 20 answers states something the sources do not support.
- Most partial answers come from list-type, comparison or cross-document questions where the top 10 chunks cannot hold the whole answer.
- Wording matters: "blocked" misses a statute that says "shall not be available"; a hand-written rewrite of another failed question retrieves the gold page at rank 1.

# Design decisions
- PyMuPDF over pypdf: about 2 broken words vs about 130 on the Contract Act.
- Hybrid over dense-only: BM25 matches exact legal terms and section numbers, dense search matches meaning; RRF combines both rankings without score tuning.
- No reranker: BGE-base and Jina-tiny were tested on the top 30 candidates and on the hybrid top 10. Neither improved hit@10 or MRR over hybrid, and they added 4–25 s per query on CPU.

# Known limitations
- Page-level gold is lenient: it can give credit when the right page is retrieved but the needed chunk is not.
- Fixed-size chunks split lists and rules across chunks; the list often sits in the next chunk.
- When a judgment quotes an Act, the judgment's chunks can crowd out the Act itself.
- gpt-4o-mini does not reliably follow some rules (qualifiers such as "solely", choosing between similar provisions).
- Ambiguous questions need rewriting; a prompt cannot guess the intended meaning.
- Small eval set: 20 questions, scored manually by one person, so the numbers are indicative, not statistically strong.
  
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
| `eval_calc_mrr_topk.py` | Retrieval evaluation: hit@10 and MRR for dense, sparse and hybrid |
| `basic_rag_pipeline.py` | Hybrid retrieval + answer generation with citations (prompt v3.1); writes answers for review |
| `cache.py` | Redis answer cache |
| `eval_mrr_topk.json` | 20 evaluation questions with gold pages |
| `docker-compose.yml` | Qdrant and Redis |

# How to run

**Requirements:** Python 3.10+, Docker, an OpenAI API key

1. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`.
3. Start Qdrant and Redis:
   ```
   docker compose up -d
   ```
4. Place the source PDFs in the input folder (see **Documents**).
5. Run the ingestion scripts in order:
   ```
   python extract_text.py pymupdf
   python chunk_documents.py
   python load_to_qdrant.py
   ```
6. Run the evaluation (uses `eval_mrr_topk.json`):
   ```
   python eval_calc_mrr_topk.py   # hit@10 and MRR for dense, sparse, hybrid
   python basic_rag_pipeline.py   # answers for manual review

# Documents

The PDFs are not included in the repo. Download them from the official sources below:

| Document | Source |
|---|---|
| Central Goods and Services Tax Act, 2017 (as on 11 June 2026) | [cgstap.gov.in](https://cgstap.gov.in/docs/common/The%20CGST%20Act%202017.pdf) |
| Indian Contract Act, 1872 | [indiacode.gov.in](https://indiacode.gov.in/items/0e782442-f035-4d53-aace-81b1552a8cf2) |
| GeM General Terms and Conditions | [gem.gov.in](https://assets-bg.gem.gov.in/resources/upload/shared_doc/gtc/GeM-GTC-40-1741175351.pdf) |
| Kailash Nath Associates vs Delhi Development Authority (9 January 2015) | [indiankanoon.org](https://indiankanoon.org/doc/70828540/) |
| Chief Commissioner of CGST v. Safari Retreats Pvt. Ltd. (Supreme Court, 3 October 2024) | [sci.gov.in](https://api.sci.gov.in/supremecourt/2019/37367/37367_2019_6_1501_56233_Judgement_03-Oct-2024.pdf) |
