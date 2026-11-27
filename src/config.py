"""Configuration for the RAG e-commerce support assistant.

All settings are overridable with environment variables (see .env.example).
No secrets are stored here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = Path(os.getenv("DOCS_DIR", str(PROJECT_ROOT / "data" / "docs")))
    index_dir: Path = Path(os.getenv("INDEX_DIR", str(PROJECT_ROOT / "data" / "index")))
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    top_k: int = _env_int("TOP_K", 4)
    chunk_size: int = _env_int("CHUNK_SIZE", 800)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 120)
    # Cosine-similarity floor below which the assistant must say it does not know.
    min_score: float = _env_float("MIN_SCORE", 0.12)
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3")
    # auto | openai | ollama | extractive
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").lower()


settings = Settings()
