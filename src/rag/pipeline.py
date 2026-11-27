"""End-to-end RAG pipeline: ingest documents, answer questions."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import settings
from .chunking import chunk_text
from .embeddings import Embedder
from .generator import UNKNOWN_ANSWER, Generator
from .loaders import load_documents
from .retriever import RetrievedChunk, Retriever
from .vector_store import VectorStore


@dataclass
class Citation:
    source: str
    snippet: str
    score: float


@dataclass
class Answer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    provider: str = "extractive"
    embedder: str = "tfidf"
    retrieved_count: int = 0


class RAGPipeline:
    def __init__(
        self,
        docs_dir: str | Path | None = None,
        index_dir: str | Path | None = None,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
    ):
        self.docs_dir = Path(docs_dir or settings.docs_dir)
        self.index_dir = Path(index_dir or settings.index_dir)
        self.embedder = embedder or Embedder(settings.embedding_model)
        self.generator = generator or Generator(
            provider=settings.llm_provider,
            openai_api_key=settings.openai_api_key,
            openai_model=settings.openai_model,
            ollama_host=settings.ollama_host,
            ollama_model=settings.ollama_model,
        )
        self.top_k = top_k or settings.top_k
        self.min_score = settings.min_score if min_score is None else min_score
        self.store: VectorStore | None = None
        self.retriever: Retriever | None = None

    # -- ingest ------------------------------------------------------------
    def ingest(self, docs_dir: str | Path | None = None) -> dict:
        docs_dir = Path(docs_dir or self.docs_dir)
        docs = load_documents(docs_dir)
        chunks = []
        for doc in docs:
            chunks.extend(
                chunk_text(
                    doc.text, source=doc.source,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
            )
        if not chunks:
            raise ValueError(f"No chunks produced from {docs_dir}")
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        store = VectorStore(dim=int(vectors.shape[1]))
        store.add(chunks, vectors)
        store.save(self.index_dir)
        self.store = store
        self.retriever = Retriever(self.embedder, store, top_k=self.top_k)
        return {
            "documents": len(docs),
            "chunks": len(chunks),
            "embedder": self.embedder.kind,
            "vector_store": store.backend,
            "index_dir": str(self.index_dir),
        }

    def load_index(self) -> bool:
        if not (self.index_dir / "chunks.json").exists():
            return False
        try:
            self.store = VectorStore.load(self.index_dir)
        except Exception:
            return False
        # The saved TF-IDF vectorizer is not persisted; re-fit the embedder
        # on the stored chunk texts so queries use the same vocabulary.
        if self.store is not None:
            self.embedder.embed_documents([c.text for c in self.store.chunks])
            self.retriever = Retriever(self.embedder, self.store, top_k=self.top_k)
        return True

    def ensure_loaded(self) -> None:
        if self.retriever is None and not self.load_index():
            self.ingest()

    # -- ask ---------------------------------------------------------------
    def ask(self, question: str) -> Answer:
        self.ensure_loaded()
        assert self.retriever is not None
        retrieved: list[RetrievedChunk] = self.retriever.retrieve(question, k=self.top_k)
        relevant = [r for r in retrieved if r.score >= self.min_score]
        if not relevant:
            return Answer(
                answer=UNKNOWN_ANSWER, citations=[], provider="extractive",
                embedder=self.embedder.kind, retrieved_count=len(retrieved),
            )
        answer_text, provider = self.generator.generate(question, relevant)
        citations = [
            Citation(source=r.source, snippet=r.snippet, score=round(r.score, 4))
            for r in relevant
        ]
        return Answer(
            answer=answer_text, citations=citations, provider=provider,
            embedder=self.embedder.kind, retrieved_count=len(retrieved),
        )
