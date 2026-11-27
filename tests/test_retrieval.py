"""Retrieval + pipeline tests. Offline: uses FakeEmbedder and an
in-memory store, no model download, no LLM call.
"""
import tempfile
from pathlib import Path

from src.rag.chunking import chunk_text
from src.rag.embeddings import FakeEmbedder
from src.rag.generator import Generator
from src.rag.pipeline import RAGPipeline
from src.rag.retriever import Retriever
from src.rag.vector_store import VectorStore


def _pipeline_with_docs(tmp_path: Path) -> RAGPipeline:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "returns-policy.md").write_text(
        "You can return items within 30 days for a full refund. "
        "Return shipping is free for damaged items.", encoding="utf-8")
    (docs / "shipping-delivery.md").write_text(
        "Delivery to Lahore takes 2 to 3 business days. "
        "Orders above PKR 2500 get free delivery.", encoding="utf-8")
    pipeline = RAGPipeline(
        docs_dir=docs, index_dir=tmp_path / "index",
        embedder=FakeEmbedder(),
        generator=Generator(provider="extractive"),
        top_k=2, min_score=0.0,
    )
    pipeline.ingest()
    return pipeline


def test_retriever_returns_relevant_source():
    embedder = FakeEmbedder()
    docs = [
        chunk_text("You can return items within 30 days.", "returns-policy.md")[0],
        chunk_text("Delivery to Lahore takes 2 to 3 days.", "shipping-delivery.md")[0],
    ]
    vectors = embedder.embed_documents([c.text for c in docs])
    store = VectorStore(dim=vectors.shape[1])
    store.add(docs, vectors)
    retriever = Retriever(embedder, store, top_k=1)
    results = retriever.retrieve("how do I return an item?")
    assert results
    assert results[0].source == "returns-policy.md"
    assert results[0].score > 0


def test_pipeline_ask_returns_citations(tmp_path):
    pipeline = _pipeline_with_docs(tmp_path)
    answer = pipeline.ask("What is the return policy?")
    assert answer.citations
    assert any(c.source == "returns-policy.md" for c in answer.citations)
    assert "30 days" in answer.answer
    assert "no LLM" in answer.answer.lower() or "extractive" in answer.answer.lower()


def test_pipeline_ask_unknown_question_says_dont_know(tmp_path):
    pipeline = _pipeline_with_docs(tmp_path)
    pipeline.min_score = 0.99  # force the guardrail
    answer = pipeline.ask("What is the capital of France?")
    assert "don't know" in answer.answer.lower()
    assert answer.citations == []


def test_ingest_counts_documents_and_chunks(tmp_path):
    pipeline = _pipeline_with_docs(tmp_path)
    result = pipeline.ingest()
    assert result["documents"] == 2
    assert result["chunks"] >= 2
    assert result["embedder"] == "fake"
