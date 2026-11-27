"""Prompt builder with guardrails.

The model is instructed to answer ONLY from the retrieved context and to
cite every factual claim as [source]. If the context does not contain the
answer, it must say it does not know instead of guessing.
"""
from __future__ import annotations

from .retriever import RetrievedChunk

SYSTEM_PROMPT = (
    "You are NovaMart's customer-support assistant. "
    "Answer ONLY using the context below, which comes from NovaMart's own "
    "policies and product documents. "
    "Cite every factual claim with the source name in square brackets, "
    "for example [returns-policy.md]. "
    "If the context does not contain the answer, say exactly: "
    "\"I don't know — this isn't covered in NovaMart's policies or product "
    "documents. Please contact support@novamart.example.\" "
    "Do not invent prices, dates, policies, or product details. "
    "Keep the answer short, friendly, and in the customer's language."
)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] Source: {c.source}\n{c.text}"
        for i, c in enumerate(chunks)
    )
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Context:\n{context or '(no context retrieved)'}\n\n"
        f"Customer question: {question}\n\n"
        "Answer:"
    )


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.source}] {c.text}" for c in chunks)
