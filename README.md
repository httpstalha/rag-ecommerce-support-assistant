# RAG E-commerce Support Assistant

### NovaMart — answers customer questions only from the store's own documents, with citations

<p align="center">
  <a href="https://github.com/httpstalha/rag-ecommerce-support-assistant/actions/workflows/ci.yml"><img src="https://github.com/httpstalha/rag-ecommerce-support-assistant/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg" alt="FastAPI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/tests-13%20passed-brightgreen.svg" alt="Tests: 13 passed">
</p>

> **Retrieval-Augmented Generation (RAG) customer-support assistant for e-commerce.**
> Built with FastAPI, FAISS and sentence-transformers — LangChain-free, with an honest offline fallback so it runs anywhere.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [See it in action](#see-it-in-action)
- [Features](#features)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Quickstart](#quickstart)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Author](#author)
- [License](#license)

---

## Why this exists

E-commerce support teams answer the same questions all day: returns, shipping time, Cash on Delivery, warranty, sizes and order tracking. Customers wait for a reply, and sales are lost while they wait.

Generic chatbots make it worse — they invent return windows, delivery charges and warranty terms the store never promised.

This assistant fixes that by grounding every answer in the store's own documents:

- **Grounded, not guessed** — every answer cites the policy or product document it came from.
- **Honest when it doesn't know** — if the answer is not in the documents, it says so and points to human support, instead of hallucinating.
- **Fast to deploy** — drop in your own policies, FAQs and product catalogue, run ingest, and it answers from your data.

The demo store is **NovaMart**, a fictional Pakistani e-commerce store with realistic policies, prices in PKR, COD, and 20 products.

## See it in action

```text
Customer: What is the return policy?
Assistant: You can return most items within 30 days of delivery
           for a full refund. [returns-policy.md]

Customer: Do you offer Cash on Delivery?
Assistant: COD is available on orders up to PKR 50,000
           anywhere in Pakistan. [payments-cod.md]

Customer: What is the capital of France?
Assistant: I don't know — this isn't covered in NovaMart's policies
           or product documents. Please contact support@novamart.example.
```

## Features

| Feature | Details |
| --- | --- |
| FastAPI backend | `GET /health`, `POST /ask`, `POST /ingest`, Pydantic models, citation output with source, snippet and score |
| LangChain-free RAG | PDF / Markdown / TXT / CSV loaders, sentence-aware chunking (800 chars, 120 overlap), top-k retrieval |
| Embeddings | `all-MiniLM-L6-v2` (384-dim) as the primary embedder, with a TF-IDF offline fallback |
| Vector search | FAISS (`IndexFlatIP`) as the primary store, with a NumPy fallback |
| Pluggable LLM | OpenAI `gpt-4o-mini` when `OPENAI_API_KEY` is set, local Ollama `llama3` when available, otherwise an honest extractive fallback that quotes the retrieved passages and labels itself as such |
| Guardrails | Minimum retrieval score and a system prompt that forbid answering from outside the documents |
| Interfaces | Streamlit UI (`app.py`), CLI (`python -m src.cli ask "..."`), and a REST API |
| Evaluation | 15 grounded questions with retrieval hit-rate and citation coverage |
| Tests | 13 pytest tests, fully offline (mocked LLM, small in-memory index) |
| Deployment | `Dockerfile` + `docker-compose.yml`, CI on every push and pull request |

## Tech stack

- **Language:** Python 3.10+
- **API:** FastAPI, Uvicorn, Pydantic
- **RAG:** sentence-transformers (`all-MiniLM-L6-v2`), FAISS, scikit-learn (TF-IDF fallback)
- **UI:** Streamlit
- **LLM providers (optional):** OpenAI, Ollama
- **Testing / CI:** pytest, GitHub Actions
- **Packaging:** Docker, Docker Compose

## Architecture

```mermaid
flowchart LR
    Docs["data/docs<br/>MD / PDF / TXT / CSV"] --> Loaders["Document loaders"]
    Loaders --> Chunk["Chunking<br/>800 chars, 120 overlap"]
    Chunk --> Embed["Embeddings<br/>all-MiniLM-L6-v2"]
    Embed --> Store["FAISS vector store"]
    Q["Customer question"] --> Retrieve["Retriever<br/>top-k = 4"]
    Store --> Retrieve
    Retrieve --> Gen["Generator<br/>OpenAI / Ollama / extractive fallback"]
    Gen --> Answer["Answer + citations<br/>or I don't know"]
```

1. **Ingest** — load documents, split them into overlapping chunks, embed them and store them in FAISS.
2. **Retrieve** — embed the question and fetch the top-k most relevant chunks, with scores.
3. **Generate** — answer only from those chunks, with a citation for each claim, or say "I don't know" when nothing relevant was retrieved.

## Project structure

```text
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
├── data/
│   └── docs/                   # NovaMart policies + products.csv (20 products)
├── eval/
│   ├── eval_questions.json     # 15 questions + expected source
│   └── run_eval.py             # Retrieval hit-rate + citation coverage
├── tests/                      # pytest: chunking, retrieval, API (offline)
├── .github/workflows/ci.yml    # CI: install deps, run pytest
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
git clone https://github.com/httpstalha/rag-ecommerce-support-assistant.git
cd rag-ecommerce-support-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add OPENAI_API_KEY for gpt-4o-mini
```

### 1. Build the index

```bash
python -m src.cli ingest
```

### 2. Ask a question

```bash
python -m src.cli ask "What is the return policy?"
```

### 3. Start the API

```bash
uvicorn src.api:app --reload --port 8000
# Interactive docs: http://localhost:8000/docs
```

### 4. Start the Streamlit UI

```bash
streamlit run app.py
```

### Docker

```bash
cp .env.example .env
docker compose up --build
# API: http://localhost:8000/health
# UI:  http://localhost:8501
```

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `POST` | `/ingest` | Rebuild the index from `data/docs` |
| `POST` | `/ask` | Ask a question, get an answer with citations |

```bash
# Health check
curl http://localhost:8000/health

# Ingest / rebuild the index
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" -d '{}'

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

## Configuration

Copy `.env.example` to `.env` and set only what you need:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `auto` | `auto` / `openai` / `ollama` / `extractive` |
| `OPENAI_API_KEY` | — | Enables `gpt-4o-mini` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama host |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `TOP_K` | `4` | Retrieved chunks per question |
| `CHUNK_SIZE` | `800` | Chunk size in characters |
| `CHUNK_OVERLAP` | `120` | Chunk overlap in characters |
| `MIN_SCORE` | `0.12` | Minimum retrieval score to answer |
| `DOCS_DIR` | `data/docs` | Documents to ingest |
| `INDEX_DIR` | `data/index` | Generated index (git-ignored) |

Never commit a real `.env` file.

## Evaluation

Run the grounded evaluation — 15 questions, each with an expected source document:

```bash
python -m eval.run_eval
```

Results are written to `eval/results.json`.

Measured locally on 2026-11-27 (15 questions, top-k = 4, TF-IDF offline fallback embedder, FAISS vector store):

| Metric | Result |
| --- | --- |
| Retrieval hit-rate | **1.000** (15 / 15) |
| Citation coverage | **1.000** (15 / 15) |

With the `all-MiniLM-L6-v2` embedder installed, re-run `python -m eval.run_eval` to refresh these numbers.

Run the tests:

```bash
python -m pytest -q
# 13 passed
```

## Limitations

- The sample knowledge base is small (5 policy documents + 20 products) and fictional; a real store should ingest its real policies, product catalogue and FAQs.
- The TF-IDF fallback is keyword-based, not semantic — retrieval quality is best with the `all-MiniLM-L6-v2` model installed.
- The extractive fallback quotes passages; it does not paraphrase or reason like an LLM.
- No authentication, rate limiting or multi-tenant isolation — add those before exposing the API publicly.
- Order tracking, refunds and account actions are not connected to a real order system; this assistant answers policy questions only.

## Roadmap

- [ ] Ingest real store data: Shopify / WooCommerce product export, help-centre articles
- [ ] Hybrid retrieval (BM25 + dense) and re-ranking
- [ ] Conversation memory for follow-up questions
- [ ] Admin UI to upload documents and re-ingest
- [ ] Human handoff: escalate to a support agent when confidence is low
- [ ] Multilingual answers (Urdu / English) for Pakistani customers

## Author

**Muhammad Talha Mazhar** — [github.com/httpstalha](https://github.com/httpstalha)

Building AI & Automation Projects with Python, based in Bahawalpur, Pakistan.

## License

MIT — see [LICENSE](LICENSE).
