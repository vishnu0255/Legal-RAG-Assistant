# Legal RAG Assistant
Ask legal questions and get cited answers from 5 Indian legal documents: the CGST Act, the Indian Contract Act, the GeM terms and 2 Supreme Court judgments.

## Demo (3 minutes)

https://github.com/user-attachments/assets/a0f8371e-648a-487f-ba5b-866d14d8056e

[Watch on YouTube](https://youtu.be/EPglmfCKi_A)

## Overview
It has two routes, both measured on the same 30 questions:
- **Basic:** one hybrid search, one answer, streamed as it is written.
- **Agentic (LangGraph):** rewrites the question, splits it if it needs two documents, and checks its own answer before showing it.

**Stack:** Python, Qdrant, OpenAI (gpt-4o-mini), BM25, LangGraph, FastAPI, Redis, Phoenix, Docker

# Results
30 questions: 26 in scope and 4 out of scope. One run per route, cache off.

| | Basic | Agentic |
|---|---|---|
| Hit@10: at least one gold page in the top 10 | **0.96** (25/26) | 0.88 (23/26) |
| MRR@10: how high the first gold page ranks | **0.74** | 0.60 |
| Recall@10: share of all gold pages found | **0.75** | 0.71 |
| Answers: success / partial / failure | 12 / 17 / 1 | 12 / 16 / 2 |
| Total time, median | **2.8 s** | 7.4 s |
| First words, median | **1.5 s** | after the checks finish |

- **Basic is the better default today:** it retrieves better, answers about as well, and is about 2.6 times faster.
- **Retrieval misses:** basic missed 1 of 26 questions and agentic missed 3. Two of those lost key words in the rewrite, and one was split into sub-queries that missed the page.
- **Out of scope:** neither route made up an answer to any of the 4 questions.

**What I learned**
- **Rewriting hurt more than it helped.** Of 17 rewritten questions, recall fell on 4 and rose on 2.
- **Splitting alone does not fix cross-document questions.** Each part searched the right document, but often still missed the right section.
- **The self-check misses missing information.** It often reports full coverage when a needed chunk was never retrieved.

Full evaluation and design notes: [docs/DETAILS.md](docs/DETAILS.md)

# How it works
**Loading the documents (once)**

```mermaid
flowchart LR
    P[5 PDFs] --> T[Text<br/>PyMuPDF] --> K[512-token<br/>chunks] --> E[Dense + BM25<br/>vectors] --> D[(Qdrant)]

    classDef store fill:#fff3cd,stroke:#b58900,color:#222
    class D store
```

**Answering a question**

```mermaid
flowchart TD
    Q([Question + route]) --> G[Input guardrails<br/>blank, length, injection]
    G -->|blocked| X([Rejected: 400 or 422])
    G -->|passed| C[(Redis cache)]
    C -->|hit| H([Disclaimer +<br/>saved answer])
    C -->|miss, basic| B1[Hybrid search in Qdrant<br/>top 10]
    C -->|miss, agentic| R1[Rewriter]

    B1 --> B2[Generate<br/>streamed live]
    B2 --> B3[Output guardrail<br/>citation check]
    B3 --> A1([Disclaimer + cited answer<br/>or Answer not found])

    R1 --> R2[Decomposer]
    R2 --> R3[Hybrid search in Qdrant<br/>top 10]
    R3 --> R4[Generate]
    R4 --> R5[Self-check<br/>+ citation check]
    R5 --> R6{Circuit<br/>breaker}
    R6 -->|retry, max 2| R4
    R6 -->|passed, full| A2([Disclaimer +<br/>cited answer])
    R6 -->|passed, partial| A3([Disclaimer + cited answer<br/>+ Not covered note])
    R6 -->|no answer in chunks| N([Disclaimer +<br/>Answer not found])
    R6 -->|not verified| V([Disclaimer + Couldn't verify<br/>+ top 3 sources])

    classDef store fill:#fff3cd,stroke:#b58900,color:#222
    classDef check fill:#e2ecff,stroke:#3b6fd4,color:#222
    classDef done fill:#dff5e3,stroke:#2e8b57,color:#222
    class C store
    class G,B3,R5,R6 check
    class X,H,A1,A2,A3,N,V done
```

Blue boxes are checks, and green boxes are what the user gets.

- **Hybrid search:** 30 dense + 30 BM25 results from Qdrant, combined with RRF, top 10 kept.
- **Rewriter and decomposer:** the first rewords everyday language into legal terms, the second splits a question only if it needs two different documents.
- **Retry:** writes the answer again from the same chunks. It does not search again.
- **Tracing:** every API request is traced in Phoenix, step by step.

**What the agentic user sees**
- **The answer:** the chunks cover the question and the self-check finds no problem. If they cover only part of it, a "Not covered" note is added.
- **"Answer not found":** the search brought back chunks, but none of them answers the question.
- **"Couldn't verify" + top 3 sources:** the answer still fails the self-check after 2 retries, a step fails, or 30 seconds run out.

**Guardrails**
- **Input:** blank questions, questions over 500 characters and obvious prompt injection attempts are rejected before any search or LLM call.
- **Output:** citations are checked against the retrieved sources, and every answer comes with an "Information only, not legal advice" notice. If a citation is invalid, basic logs it and does not cache the answer, and agentic treats it as a failed check.

**Also included:** a Redis answer cache, streaming, JSON logs with request ids, and safe error messages.

# Design decisions
- **Hybrid search:** BM25 matches exact legal terms, dense search matches meaning. MRR: hybrid 0.74, dense 0.72, BM25 0.68.
- **No reranker:** BGE raised MRR to 0.80 but added about 30 s per question on CPU. Jina added about 5 s and lowered it to 0.73.
- **Circuit breaker in code, not an LLM:** plain if/else rules are easy to test and always behave the same way.

# Known limitations
- Fixed-size chunks can split a list from its heading, so half of it is missed.
- If the section number is only known after reading a judgment, a second search is needed. This is not built yet.
- Page-level scoring is lenient: the wrong chunk on the right page still gets credit.
- Small evaluation: 30 questions, one run per route, one reviewer. Agentic results vary between runs.
- The prompt injection check matches known phrases, so a reworded attack can get through.

# How to run
**You need:** Python 3.10+, Docker, an OpenAI API key, and the PDFs listed below in `documents/raw_pdfs/`.

1. Install the packages, then copy `.env.example` to `.env` and add your `OPENAI_API_KEY`:
   ```
   pip install -r requirements.txt
   ```
2. Start Qdrant, Redis and Phoenix, then load the documents:
   ```
   docker compose up -d
   python extract_text.py pymupdf
   python chunk_documents.py
   python load_to_qdrant.py
   ```
3. Start the API, then try it at http://127.0.0.1:8000/docs:
   ```
   python -m uvicorn main:app --port 8000
   ```
4. Or see the live steps from a second terminal:
   ```
   python test_api.py
   python test_api.py agentic "your question"
   ```
5. Run the evaluations:
   ```
   python eval_calc_mrr_topk.py     # basic: retrieval metrics
   python basic_rag_pipeline.py     # basic: answers for review
   python eval_agentic_30q.py       # agentic: metrics and answers
   ```

`eval_mrr_topk.json` has the 30 questions with their gold pages. Both routes are scored by one shared function in `eval_metrics.py`.

# Documents

The PDFs are not in the repo. Save them under these exact names:

| Document | Save as | Source |
|---|---|---|
| Central Goods and Services Tax Act, 2017 (as on 11 June 2026) | `CGST-act.pdf` | [cgstap.gov.in](https://cgstap.gov.in/docs/common/The%20CGST%20Act%202017.pdf) |
| Indian Contract Act, 1872 | `contract-act.pdf` | [indiacode.gov.in](https://indiacode.gov.in/items/0e782442-f035-4d53-aace-81b1552a8cf2) |
| GeM General Terms and Conditions | `GeM-Contract.pdf` | [gem.gov.in](https://assets-bg.gem.gov.in/resources/upload/shared_doc/gtc/GeM-GTC-40-1741175351.pdf) |
| Kailash Nath Associates vs Delhi Development Authority (9 January 2015) | `M_S_Kailash_Nath_Associates_vs_Delhi_Development_Authority_Anr_on_9_January_2015.pdf` | [indiankanoon.org](https://indiankanoon.org/doc/70828540/) |
| Chief Commissioner of CGST v. Safari Retreats Pvt. Ltd. (Supreme Court, 3 October 2024) | `tax_credit_judgement.pdf` | [sci.gov.in](https://api.sci.gov.in/supremecourt/2019/37367/37367_2019_6_1501_56233_Judgement_03-Oct-2024.pdf) |
