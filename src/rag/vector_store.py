"""Vector store: FAISS when available, NumPy in-memory otherwise.

The interface is identical either way, so tests and the offline fallback
do not need FAISS installed. FAISS (IndexFlatIP over L2-normalised
vectors) is the production path.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import DocumentChunk


@dataclass
class SearchResult:
    chunk: DocumentChunk
    score: float


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.chunks: list[DocumentChunk] = []
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._faiss_index = None
        self.backend = "numpy"
        try:
            import faiss  # type: ignore

            self._faiss_index = faiss.IndexFlatIP(dim)
            self.backend = "faiss"
        except Exception:
            self._faiss_index = None

    def add(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[1] != self.dim:
            # First batch defines the dimension (TF-IDF fallback).
            self.dim = int(vectors.shape[1])
            if self._faiss_index is not None:
                import faiss  # type: ignore

                self._faiss_index = faiss.IndexFlatIP(self.dim)
        self.chunks.extend(chunks)
        self._vectors = (
            np.vstack([self._vectors, vectors])
            if self._vectors.size
            else vectors
        )
        if self._faiss_index is not None:
            self._faiss_index.add(vectors)

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[SearchResult]:
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q, k)
            return [
                SearchResult(chunk=self.chunks[int(i)], score=float(s))
                for s, i in zip(scores[0], indices[0])
                if int(i) >= 0
            ]
        scores = self._vectors @ q[0]
        order = np.argsort(-scores)[:k]
        return [
            SearchResult(chunk=self.chunks[int(i)], score=float(scores[int(i)]))
            for i in order
        ]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._vectors)
        meta = [
            {"text": c.text, "source": c.source, "chunk_id": c.chunk_id,
             "metadata": c.metadata or {}}
            for c in self.chunks
        ]
        (directory / "chunks.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self._faiss_index is not None:
            import faiss  # type: ignore

            faiss.write_index(self._faiss_index, str(directory / "faiss.index"))

    @classmethod
    def load(cls, directory: str | Path, dim: int = 384) -> "VectorStore":
        directory = Path(directory)
        meta = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(directory / "vectors.npy")
        store = cls(dim=int(vectors.shape[1]) if vectors.size else dim)
        chunks = [
            DocumentChunk(text=m["text"], source=m["source"],
                          chunk_id=m["chunk_id"], metadata=m.get("metadata"))
            for m in meta
        ]
        # Bypass add() so a saved FAISS index is not double-counted.
        store.chunks = chunks
        store._vectors = vectors
        if store._faiss_index is not None and vectors.size:
            store._faiss_index.add(vectors)
        return store

    def __len__(self) -> int:
        return len(self.chunks)
