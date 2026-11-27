"""Embeddings.

Primary embedder: ``sentence-transformers/all-MiniLM-L6-v2`` (384 dims),
as named in the README. It is loaded lazily so importing this module never
downloads a model.

Offline fallback: if sentence-transformers (or its model) is unavailable,
a TF-IDF embedder is used instead. The fallback is honest about what it is
— it is keyword-based, not semantic — and the pipeline reports which
embedder was actually used. Tests use the fallback / a fake embedder so
they run fully offline.
"""
from __future__ import annotations

import numpy as np


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.kind = "tfidf"  # replaced with "minilm" once the model loads
        self._model = None
        self._vectorizer = None
        self.dim = 384

    # -- primary ---------------------------------------------------------
    def _try_load_minilm(self) -> bool:
        if self._model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self.kind = "minilm"
            self.dim = int(self._model.get_sentence_embedding_dimension())
            return True
        except Exception:
            self._model = None
            return False

    # -- fallback --------------------------------------------------------
    def _tfidf_encode(self, texts: list[str], *, fit: bool) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self._vectorizer is None or fit:
            self._vectorizer = TfidfVectorizer(max_features=384, stop_words="english")
            matrix = self._vectorizer.fit_transform(texts)
        else:
            matrix = self._vectorizer.transform(texts)
        arr = matrix.toarray().astype(np.float32)
        # L2-normalise so cosine similarity is a plain dot product.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.dim = arr.shape[1]
        return arr / norms

    # -- public API ------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._try_load_minilm():
            assert self._model is not None
            return np.asarray(
                self._model.encode(texts, normalize_embeddings=True),
                dtype=np.float32,
            )
        return self._tfidf_encode(texts, fit=True)

    def embed_query(self, text: str) -> np.ndarray:
        if self._model is not None:
            return np.asarray(
                self._model.encode([text], normalize_embeddings=True),
                dtype=np.float32,
            )[0]
        if self._vectorizer is None:
            # No corpus was embedded yet: fit on the query alone so the
            # call still returns a usable (if uninformative) vector.
            return self._tfidf_encode([text], fit=True)[0]
        return self._tfidf_encode([text], fit=False)[0]


class FakeEmbedder:
    """Deterministic keyword-overlap embedder for tests only.

    Vectors are 8-dim counts of a fixed vocabulary, L2-normalised.
    """

    VOCAB = ["return", "ship", "cod", "warranty", "price", "size", "track", "pay"]

    def __init__(self) -> None:
        self.kind = "fake"
        self.dim = len(self.VOCAB)

    def _encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            low = text.lower()
            vec = np.array([low.count(w) for w in self.VOCAB], dtype=np.float32)
            norm = np.linalg.norm(vec)
            rows.append(vec / norm if norm else vec)
        return np.asarray(rows, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]
