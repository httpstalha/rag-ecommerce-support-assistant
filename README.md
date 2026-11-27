# RAG E-commerce Support Assistant — NovaMart

**Retrieval-Augmented Generation (RAG) customer-support assistant for e-commerce, built with FastAPI, FAISS, and sentence-transformers — no LangChain required.**

[![CI](https://github.com/httpstalha/rag-ecommerce-support-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/httpstalha/rag-ecommerce-support-assistant/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Keywords: RAG, retrieval-augmented generation, e-commerce customer support, FastAPI, FAISS, sentence-transformers, all-MiniLM-L6-v2, Python, Streamlit, chatbot, support automation.

## The problem

E-commerce stores get the same customer-support questions again and again — returns, shipping time, Cash on Delivery (COD), warranty, sizes, order tracking. Support teams waste hours on repeat answers, customers wait for replies, and sales are lost while they wait.

Worse, generic chatbots hallucinate: they invent return windows, delivery charges, and warranty terms that the store never promised.

## The solution

A RAG assistant that answers **only from the store's own policies and product documents**, with a citation for every answer:

- Ask *"What is the return policy?"* → a 30-day return answer, cited to `returns-policy.md`.
- Ask *"Do you offer COD?"* → the COD limit and rules, cited to `payments-cod.md`.
- Ask something that is **not in the documents** → it says *"I don't know"* and points to human support, instead of guessing.

The demo store is **NovaMart**, a fictional Pakistani e-commerce store, with realistic policies, prices in PKR, COD, and 20 products.

## Features

- **FastAPI backend** — `GET /health`, `POST /ask`, `POST /ingest`, with Pydantic request/response models and citation output (source file + snippet + score).
- **LangChain-free RAG pipeline** — document loaders (PDF, Markdown, TXT, CSV), sentence-aware chunking with overlap, `all-MiniLM-L6-v2` embeddings, FAISS vector search, top-k retrieval.
- **Pluggable LLM** — OpenAI `gpt-4o-mini` when `OPENAI_API_KEY` is set, local Ollama `llama3` when available, otherwise an **honest extractive fallback** that quotes the retrieved passages and labels itself as such. It never pretends to be an LLM.
- **Guardrails** — a minimum retrieval score and a system prompt that forbid answering from outside the documents.
- **Streamlit UI** (`app.py`) and a **CLI** (`python -m src.cli ask "..."`).
- **Evaluation** — 15 grounded questions in `eval/` with retrieval hit-rate and citation coverage.
- **Tests** — pytest suite that runs fully offline (mocked LLM, small in-memory index).
- **Docker** — `Dockerfile` + `docker-compose.yml` for the API and UI.

## Architecture

```mermaid
flowchart LR
    Docs[data/docs\nMD / PDF / TXT / CSV] --> Loaders[Document loaders]
    Loaders --> Chunk[Chunking\n800 chars, 120 overlap]
    Chunk --> Embed[Embeddings\nall-MiniLM-L6-v2]
    Embed --> Store[FAISS vector store]
    Q[Customer question] --> Retrieve[Retriever\ntop-k = 4]
    Store --> Retrieve
    Retrieve --> Gen[Generator\nOpenAI / Ollama /\nextractive fallback]
    Gen --> Answer[Answer + citations\nor "I don't know"]
```

## Project structure

```
rag-ecommerce-support-assistant/
├── app.py                      # Streamlit UI
├── src/
│   ├── api.py                  # FastAPI: /health, /ask, /ingest
│   ├── cli.py                  # CLI: ingest / ask
│   ├── config.py               # Settings from environment variables
│   └── rag/
│       ├── loaders.py          # PDF / MD / TXT / CSV loaders
│       ├── chunking.py         # Sentence-aware chunking with overlap
│       ├── embeddings.py       # MiniLM (primary) + TF-IDF offline fallback
│       ├── vector_store.py     # FAISS (primary) + NumPy fallback
│       ├── retriever.py        # Top-k retrieval with scores
│       ├── prompt.py           # Guardrail prompt + citations
│       ├── generator.py        # OpenAI / Ollama / extractive fallback
│       └── pipeline.py         # Ingest + ask orchestration
├── data/docs/                  # NovaMart policies + products.csv (20 products)
├── eval/
│   ├── eval_questions.json     # 15 questions + expected source
│   └── run_eval.py             # Retrieval hit-rate + citation coverage
├── tests/                      # pytest: chunking, retrieval, API (offline)
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## Quickstart

```bash
git clone https://github.com/httpstalha/rag-ecommerce-support-assistant.git
cd rag-ecommerce-support-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add OPENAI_API_KEY for gpt-4o-mini

# 1. Build the index from data/docs
python -m src.cli ingest

# 2. Ask a question (extractive fallback if no LLM is configured)
python -m src.cli ask "What is the return policy?"

# 3. Or start the API
uvicorn src.api:app --reload --port 8000
# Docs: http://localhost:8000/docs

# 4. Or start the Streamlit UI
streamlit run app.py
```

### Docker

```bash
cp .env.example .env
docker compose up --build
# API: http://localhost:8000/health
# UI:  http://localhost:8501
```

## API examples

```bash
# Health check
curl http://localhost:8000/health

# Ingest / rebuild the index
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d '{}'

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Do you offer Cash on Delivery?"}'
```

Example response:

```json
{
  "answer": "Extractive answer (no LLM configured) — based only on NovaMart's documents:\n- COD is available on orders up to PKR 50,000 anywhere in Pakistan. [payments-cod.md]",
  "citations": [
    {"source": "payments-cod.md", "snippet": "COD is available on orders up to PKR 50,000…", "score": 0.42}
  ],
  "provider": "extractive",
  "embedder": "tfidf",
  "retrieved_count": 4
}
```

With `OPENAI_API_KEY` set, `provider` becomes `openai` and the answer is a short, cited paragraph from `gpt-4o-mini` instead of quoted passages.

## Evaluation

Run the grounded evaluation (15 questions, each with an expected source document):

```bash
python -m eval.run_eval
```

Results are written to `eval/results.json`.

<!-- EVAL_RESULTS_START -->
Measured locally on 2026-11-27 (15 questions, top-k = 4, TF-IDF offline fallback embedder, FAISS vector store — see `eval/results.json`):

| Metric | Result |
|---|---|
| Retrieval hit-rate | **1.000** (15 / 15) |
| Citation coverage | **1.000** (15 / 15) |

With the `all-MiniLM-L6-v2` embedder installed, re-run `python -m eval.run_eval` to refresh these numbers.
<!-- EVAL_RESULTS_END -->

## Limitations

- The sample knowledge base is small (5 policy documents + 20 products) and fictional; a real store should ingest its real policies, product catalogue, and FAQs.
- The TF-IDF fallback is keyword-based, not semantic — retrieval quality is best with the `all-MiniLM-L6-v2` model installed and downloaded.
- The extractive fallback quotes passages; it does not paraphrase or reason like an LLM.
- No authentication, rate limiting, or multi-tenant isolation — add those before exposing the API publicly.
- Order tracking, refunds, and account actions are not connected to a real order system; this assistant answers policy questions only.

## Roadmap

- [ ] Ingest real store data: Shopify / WooCommerce product export, help-centre articles
- [ ] Hybrid retrieval (BM25 + dense) and re-ranking
- [ ] Conversation memory for follow-up questions
- [ ] Admin UI to upload documents and re-ingest
- [ ] Human handoff: escalate to a support agent when confidence is low
- [ ] Multilingual answers (Urdu / English) for Pakistani customers

## License

MIT — see [LICENSE](LICENSE).
