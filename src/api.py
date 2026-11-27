"""FastAPI backend for the NovaMart RAG support assistant.

Endpoints:
    GET  /health   — liveness, no model load required
    POST /ingest   — (re)build the FAISS / NumPy index from data/docs
    POST /ask      — ask a question, get an answer with citations

Run:  uvicorn src.api:app --reload --port 8000
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from fastapi import FastAPI

from .config import settings
from .rag.pipeline import Answer, RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000,
                          examples=["What is the return policy?"])


class CitationOut(BaseModel):
    source: str
    snippet: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    provider: str
    embedder: str
    retrieved_count: int


class IngestRequest(BaseModel):
    docs_dir: str | None = None


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    embedder: str
    vector_store: str
    index_dir: str


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "rag-ecommerce-support-assistant"
    embedder: str = settings.embedding_model


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    app = FastAPI(
        title="NovaMart RAG Support Assistant",
        description=(
            "Answers e-commerce customer-support questions only from "
            "NovaMart's own policies and product documents, with citations."
        ),
        version="0.1.0",
    )
    app.state.pipeline = pipeline or RAGPipeline()

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest | None = None) -> IngestResponse:
        result = app.state.pipeline.ingest(
            docs_dir=(payload.docs_dir if payload else None)
        )
        return IngestResponse(**result)

    @app.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        result: Answer = app.state.pipeline.ask(payload.question)
        return AskResponse(
            answer=result.answer,
            citations=[
                CitationOut(source=c.source, snippet=c.snippet, score=c.score)
                for c in result.citations
            ],
            provider=result.provider,
            embedder=result.embedder,
            retrieved_count=result.retrieved_count,
        )

    return app


app = create_app()
