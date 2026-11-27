"""API tests. Offline: the app is built with a small FakeEmbedder
pipeline over two temporary documents; no model download, no LLM call.
"""
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.rag.embeddings import FakeEmbedder
from src.rag.generator import Generator
from src.rag.pipeline import RAGPipeline


@pytest.fixture()
def client(tmp_path):
    docs = Path(tmp_path) / "docs"
    docs.mkdir()
    (docs / "returns-policy.md").write_text(
        "You can return items within 30 days for a full refund.", encoding="utf-8")
    pipeline = RAGPipeline(
        docs_dir=docs, index_dir=Path(tmp_path) / "index",
        embedder=FakeEmbedder(),
        generator=Generator(provider="extractive"),
        top_k=2, min_score=0.0,
    )
    pipeline.ingest()
    return TestClient(create_app(pipeline))


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ask_returns_answer_and_citations(client):
    resp = client.post("/ask", json={"question": "What is the return policy?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "30 days" in body["answer"]
    assert body["citations"]
    assert body["citations"][0]["source"] == "returns-policy.md"
    assert body["provider"] == "extractive"


def test_ask_validates_empty_question(client):
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422


def test_ingest_endpoint(client):
    resp = client.post("/ingest", json={})
    assert resp.status_code == 200
    assert resp.json()["documents"] == 1
    assert resp.json()["chunks"] >= 1
