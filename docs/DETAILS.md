# Legal RAG Assistant
Legal RAG Assistant is an end-to-end legal Retrieval-Augmented Generation (RAG) system built on 5 Indian legal documents (CGST Act, Indian Contract Act, GeM terms, 2 Supreme Court judgments). It searches with dense + BM25 hybrid search (RRF) and answers using only the retrieved passages, with citations to the document, page and chunk.

It has two routes, and both are measured on the same 30 questions:
- **Basic:** one search, one answer, streamed as it is written.
- **Agentic (LangGraph):** rewrites and splits the question, checks its own answer, and says "Couldn't verify" instead of showing a rejected answer.

Stack: Python, Qdrant, OpenAI (gpt-4o-mini, text-embedding-3-small), BM25 (fastembed), LangGraph, FastAPI, Redis, Phoenix, Docker

# Results in short
- **The basic route is the better default today.** It retrieves better (recall@10 0.75 vs 0.68), its answers are about as good, and it is about 3 times faster (median 2.9 s vs 9.2 s).
- **The agentic route is not a clear gain yet.** Compared with basic, its results were better on 3 questions, the same on 16, worse on 10 and mixed on 1. The main cause found so far is the query rewriter, which can remove words that match the source.
- **Most answers that fall short are incomplete, not invented.** The usual cause is a missing chunk, or a retrieved chunk the model did not use.

# Features
  - **Chunking:** page-by-page recursive splitting, 512 tokens
  - **Hybrid retrieval:** text-embedding-3-small (dense) + BM25 (sparse) in Qdrant, 30 candidates each, combined with Reciprocal Rank Fusion, top 10 kept
  - **Grounded answers with citations:** short source ids, checked in code against the retrieved sources, then shown as [Doc, Page, Chunk]
  - **Refusal handling:** "Answer not found." when the sources do not have the answer
  - **Agentic route (LangGraph):** query rewriting, decomposition for cross-document questions, self-check, and a circuit breaker with at most 2 retries and a 30-second limit
  - **Guardrails:** blank questions and prompt injection phrases are rejected with a 400 before any search or LLM call; citations are checked against the retrieved sources, and a basic answer with an invalid citation is logged and not cached; every answer stream starts with a disclaimer
  - **Streaming (SSE):** basic streams the answer; agentic streams its progress, then the final answer once it is checked
  - **Redis answer cache:** versioned keys (route, prompt or agentic version, model, retrieval settings), 1-day expiry; evaluation runs never use it. If Redis is down, questions are still answered
  - **FastAPI:** one `/query` endpoint with a `route` parameter, and a 500-character question limit
  - **JSON logging:** one summary line per request with a request id and the cache result (hit, miss, error or off), written to the terminal and to `logs/app.log`; users see a safe message, never the raw error
  - **Tracing (Phoenix):** each API request is one trace. It shows the time of each step: retrieval and the LLM call in basic, every graph step in agentic. LLM calls include the full prompt and reply, and traces are sent in the background
  - **Evaluation harness:** 30 questions with gold pages; a separate script for each route, with hit@10, MRR@10 and recall@10 calculated by one shared function (`eval_metrics.py`); answers reviewed by hand

# System Architecture
- **Offline ingestion:** PDF → PyMuPDF extraction and cleaning → 512-token chunks → dense + BM25 vectors → Qdrant (682 chunks)
- **Basic route:** question → cache check → hybrid search (top 10) → gpt-4o-mini → cited answer
- **Agentic route:** question → cache check → rewriter → decomposer → hybrid search (top 10) → generate → self-check → circuit breaker → final answer, or back to generate
- **Offline evaluation:** 30 questions with gold pages → retrieval metrics → answers from both routes → manual scoring

**How the agentic route decides**

| Step | What it does |
|---|---|
| Rewriter | Rewords everyday language into legal terms |
| Decomposer | Splits the question only if it needs two different documents, and searches each part inside its own document |
| Self-check | Judges the answer: do the chunks cover the question, and is every statement supported? It never rewrites the answer |
| Circuit breaker | Reads the self-check result and decides what the user sees. Plain if/else rules, no LLM |

**What the user sees**
- **The answer:** the chunks cover the question and the self-check finds no problem. If they cover only part of it, a "Not covered" note is added.
- **"Answer not found":** the search brought back chunks, but none of them answers the question. No retry, because a retry does not search again.
- **"Couldn't verify" + top 3 sources:** the chunks cover at least part of the question, but the answer still fails the self-check after 2 retries. Also used if a step fails or the 30 seconds run out.

# Evaluation
30 questions: 26 in scope (6 of them need two documents) and 4 out of scope. One full run per route, with the cache off.

## Retrieval (26 in-scope questions)

| Metric | Basic | Agentic |
|---|---|---|
| Hit@10: at least one gold page in the top 10 | **0.96** (25/26) | 0.88 (23/26) |
| MRR@10: how high the first gold page ranks | **0.74** | 0.62 |
| Recall@10: share of all gold pages found | **0.75** | 0.68 |

The two extra misses in the agentic route: one question lost its key words in the rewrite, and one was split into sub-queries that missed the page.

Hit@10 is the most lenient of the three: it counts a question as found even if only one of several gold pages came back.
## Answers (all 30 questions, scored by hand)

| Result | Basic | Agentic |
|---|---|---|
| Success | 13 | 12 |
| Partial | 16 | 16 |
| Failure | 1 | 2 |

- **Success:** correct and complete, or a correct "Answer not found".
- **Partial:** useful or safe, but something is missing, wrong or could not be verified.
- **Failure:** does not answer the question that was asked.
- **Faithfulness:** 23 of 30 basic answers and 24 of 30 agentic answers stay true to the retrieved text. The others misstate something in it, for example by giving a lawyer's argument as the court's view.
- **Out-of-scope questions:** basic refused all 4 with "Answer not found". Agentic refused 3 and returned "Couldn't verify" for the other. Neither made up an answer.

## Latency (30 questions, cache off)

| Time | Basic | Agentic |
|---|---|---|
| Total, median | **2.9 s** | 9.2 s |
| Total, fastest to slowest | 1.4 to 5.4 s | 6.4 to 26.0 s |
| First words of the answer, median | **1.5 s** | after the checks finish |

- In the basic route, retrieval takes 0.6 s at the median. The rest is the model writing the answer.
- In the agentic route, the 25 questions with no retry took 8.5 s at the median. The 5 with retries took 12.3 to 26.0 s.
- The agentic route sends a progress update after each step, so the user is not looking at an empty screen.

## Key findings
- **Rewriting hurt more than it helped.** Of the 17 in-scope questions that were rewritten but not split, recall fell on 4, rose on 1 and stayed the same on 12. For example, "elimination *rule* while *creating* bid" became "elimination *criterion* while *submitting* a bid", and the right page dropped out of the top 10.
- **Splitting alone does not fix cross-document questions.** Each part searched the right document, but the needed section was often still not found. Only 1 of 6 cross-document questions had the right chunk from both documents, the same as basic.
- **Splitting a single-document question can break it.** One question was split into two searches of the same Act and returned "Answer not found". Splitting only across documents fixed the search (recall 0.5 to 1.0), and the question is now answered, though not fully.
- **The self-check misses missing information.** It often reports full coverage when a needed chunk was never retrieved.
- **Refusing is not free.** "Couldn't verify" avoided showing some unsupported claims, but it also cost the slowest responses.

# Design decisions
- **PyMuPDF over pypdf:** about 2 broken words vs about 130 on the Contract Act.
- **Hybrid over dense only:** BM25 matches exact legal terms and section numbers, and dense search matches meaning. MRR on the 26 in-scope questions: hybrid 0.74, dense 0.72, BM25 0.68.
- **No reranker:** BGE-base raised MRR from 0.74 to 0.80, but added about 30 s per question on CPU. Jina-tiny lowered it to 0.73 and added about 5 s. Neither can change recall, because they only reorder the same 10 chunks.
- **Circuit breaker in code, not an LLM:** the rules are easy to test and always behave the same way.
- **Self-check only judges:** a rejected draft is never shown to the user.
- **The route is chosen by the caller:** a router model was left out, because agentic is not clearly better yet.

# Known limitations
- **Section not found:** some questions miss the chunk they need, mostly in the cross-document questions and long lists.
- **Lists cut in half:** fixed-size, page-by-page chunks can leave a lead-in on one page and its list in the next chunk.
- **Lawyers' arguments in judgments:** the model can present counsel's submissions as the court's view.
- **Two-step questions:** if the section number is only known after reading the judgment, a second search is needed. This is not built yet.
- **Self-check:** it can miss missing chunks, can pass a citation that does not support the claim, and its verdict can change between runs.
- **Reversed meaning:** an answer can cite the right section but state the opposite. For example, both routes said a surety is liable where Section 139 of the Contract Act says the surety is discharged, and the self-check passed it.
- **Prompt injection check:** it matches known phrases, so a reworded attack can get through.
- **Rewriter:** it often rewrites questions that already use the right words.
- **Page-level scoring is lenient:** the wrong chunk on a gold page still gets credit.
- **Same-document questions that need two sections are not split,** by design.
- **Small evaluation:** 30 questions, one run per route, reviewed by one person. Agentic results vary between runs. The numbers are indicative, not statistically strong.

# Future improvements
- Structure-aware chunking: one section per chunk, with its title and section number
- Decide on the rewriter: search with both the original and the rewritten question, or switch it off
- Search again on a retry, and add neighbouring chunks
- Check in code that a section named in a sentence appears in the cited chunk
- A router, or basic escalating to agentic when it cannot answer
- Mask personal data (such as PAN, phone numbers and emails) in questions before the LLM call
- A simple UI

# Project structure

| File | Purpose |
|---|---|
| `extract_text.py` | Extracts and cleans text from the PDFs, page by page (PyMuPDF) |
| `chunk_documents.py` | Splits pages into 512-token chunks |
| `load_to_qdrant.py` | Embeds the chunks (dense + BM25) and loads them into Qdrant |
| `basic_rag_pipeline.py` | Basic route; also runs the basic answer evaluation |
| `agentic_rag_pipeline.py` | Agentic route (LangGraph) |
| `main.py` | FastAPI app: `/query` and `/health` |
| `guardrails.py` | Prompt injection check and disclaimer |
| `cache.py` | Redis answer cache |
| `app_logging.py` | JSON logging and safe error messages |
| `test_api.py` | Calls the running API from a terminal and shows the live steps |
| `eval_mrr_topk.json` | 30 evaluation questions with gold pages |
| `eval_metrics.py` | Retrieval scoring shared by both routes |
| `eval_calc_mrr_topk.py` | Retrieval evaluation: dense, BM25, hybrid and two rerankers |
| `eval_agentic_30q.py` | Agentic evaluation: retrieval metrics, answers and timings |
| `docker-compose.yml` | Qdrant, Redis and Phoenix |

# How to run

**Requirements:** Python 3.10+, Docker, an OpenAI API key

1. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env`, add your `OPENAI_API_KEY`, and set `CACHE_ENABLED=True` to use the Redis cache.
3. Start Qdrant, Redis and Phoenix:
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
6. Start the API and open http://127.0.0.1:8000/docs to try it. Traces appear at http://127.0.0.1:6006, in the `legal-rag` project (the first start of Phoenix can take a few minutes; it runs without a login, for local use only):
   ```
   python -m uvicorn main:app --port 8000
   ```
7. In a second terminal, see the live steps:
   ```
   python test_api.py                          # basic route
   python test_api.py agentic                  # agentic route
   python test_api.py agentic "your question"
   ```
8. Run the evaluations (they never use the cache):
   ```
   python eval_calc_mrr_topk.py          # retrieval metrics; replaces its old CSV
   python basic_rag_pipeline.py          # basic answers for review
   python eval_agentic_30q.py            # agentic metrics and answers
   python eval_agentic_30q.py 14 23      # only these questions
   ```

**Example request** to `POST /query` (`route` is `basic` by default):
```json
{"question": "What is a contract of guarantee?", "route": "agentic"}
```

# Documents

The PDFs are not included in the repo. Download them from the sources below and save them under these names; the file name becomes the document id used in `eval_mrr_topk.json`:

| Document | Save as | Source |
|---|---|---|
| Central Goods and Services Tax Act, 2017 (as on 11 June 2026) | `CGST-act.pdf` | [cgstap.gov.in](https://cgstap.gov.in/docs/common/The%20CGST%20Act%202017.pdf) |
| Indian Contract Act, 1872 | `contract-act.pdf` | [indiacode.gov.in](https://indiacode.gov.in/items/0e782442-f035-4d53-aace-81b1552a8cf2) |
| GeM General Terms and Conditions | `GeM-Contract.pdf` | [gem.gov.in](https://assets-bg.gem.gov.in/resources/upload/shared_doc/gtc/GeM-GTC-40-1741175351.pdf) |
| Kailash Nath Associates vs Delhi Development Authority (9 January 2015) | `M_S_Kailash_Nath_Associates_vs_Delhi_Development_Authority_Anr_on_9_January_2015.pdf` | [indiankanoon.org](https://indiankanoon.org/doc/70828540/) |
| Chief Commissioner of CGST v. Safari Retreats Pvt. Ltd. (Supreme Court, 3 October 2024) | `tax_credit_judgement.pdf` | [sci.gov.in](https://api.sci.gov.in/supremecourt/2019/37367/37367_2019_6_1501_56233_Judgement_03-Oct-2024.pdf) |