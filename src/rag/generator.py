"""Pluggable answer generator.

Providers, in order when ``LLM_PROVIDER=auto``:
1. OpenAI ``gpt-4o-mini`` — only when ``OPENAI_API_KEY`` is set.
2. Ollama ``llama3`` — only when the local Ollama server answers.
3. Extractive fallback — NO LLM. The answer is assembled verbatim from
   the most relevant retrieved passages, with citations, and is labelled
   as such. It never pretends to be an LLM, and it never invents an
   answer: when nothing relevant was retrieved it says it does not know.

Set ``LLM_PROVIDER=openai`` / ``ollama`` / ``extractive`` to force one.
"""
from __future__ import annotations

import os

import httpx

from .prompt import SYSTEM_PROMPT, build_prompt
from .retriever import RetrievedChunk

UNKNOWN_ANSWER = (
    "I don't know — this isn't covered in NovaMart's policies or product "
    "documents. Please contact support@novamart.example."
)


class Generator:
    def __init__(
        self,
        provider: str = "auto",
        openai_api_key: str | None = None,
        openai_model: str = "gpt-4o-mini",
        ollama_host: str = "http://localhost:11434",
        ollama_model: str = "llama3",
    ):
        self.provider = (provider or "auto").lower()
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.openai_model = openai_model
        self.ollama_host = ollama_host.rstrip("/")
        self.ollama_model = ollama_model
        self.used_provider = "extractive"

    # -- provider detection ------------------------------------------------
    def _ollama_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.ollama_host}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            return False

    def resolve_provider(self) -> str:
        if self.provider == "extractive":
            return "extractive"
        if self.provider == "openai":
            return "openai" if self.openai_api_key else "extractive"
        if self.provider == "ollama":
            return "ollama" if self._ollama_available() else "extractive"
        # auto
        if self.openai_api_key:
            return "openai"
        if self._ollama_available():
            return "ollama"
        return "extractive"

    # -- generation --------------------------------------------------------
    def generate(self, question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
        """Return (answer, provider_used)."""
        if not chunks:
            self.used_provider = "extractive"
            return UNKNOWN_ANSWER, "extractive"

        provider = self.resolve_provider()
        self.used_provider = provider
        if provider == "openai":
            try:
                return self._generate_openai(question, chunks), "openai"
            except Exception:
                # Never fail the request because the LLM is down:
                # fall back honestly to the extractive answer.
                return self._generate_extractive(question, chunks), "extractive"
        if provider == "ollama":
            try:
                return self._generate_ollama(question, chunks), "ollama"
            except Exception:
                return self._generate_extractive(question, chunks), "extractive"
        return self._generate_extractive(question, chunks), "extractive"

    def _generate_openai(self, question: str, chunks: list[RetrievedChunk]) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.openai_api_key)
        resp = client.chat.completions.create(
            model=self.openai_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, chunks)},
            ],
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip()

    def _generate_ollama(self, question: str, chunks: list[RetrievedChunk]) -> str:
        resp = httpx.post(
            f"{self.ollama_host}/api/generate",
            json={
                "model": self.ollama_model,
                "prompt": build_prompt(question, chunks),
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        return (resp.json().get("response") or "").strip()

    def _generate_extractive(self, question: str, chunks: list[RetrievedChunk]) -> str:
        """Honest, non-LLM answer: quote the retrieved passages.

        The label makes it explicit that no language model wrote this.
        """
        lines = [
            "Extractive answer (no LLM configured) — based only on NovaMart's "
            "documents:"
        ]
        for chunk in chunks[:3]:
            lines.append(f"- {chunk.text.strip()} [{chunk.source}]")
        return "\n".join(lines)
