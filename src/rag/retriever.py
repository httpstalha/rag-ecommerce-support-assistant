"""Retriever: embed a question, search the store, return cited chunks."""
from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Embedder
from .vector_store import SearchResult, VectorStore


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_id: str
    score: float

    @property
    def snippet(self) -> str:
        return self.text[:300]


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 4):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        if not question.strip():
            return []
        query_vector = self.embedder.embed_query(question)
        results: list[SearchResult] = self.store.search(
            query_vector, k=k or self.top_k
        )
        return [
            RetrievedChunk(
                text=r.chunk.text, source=r.chunk.source,
                chunk_id=r.chunk.chunk_id, score=r.score,
            )
            for r in results
        ]
