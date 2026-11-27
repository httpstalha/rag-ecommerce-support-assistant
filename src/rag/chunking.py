"""Text chunking with overlap.

Chunks are character-based, sentence-aware, and keep their source file so
every answer can cite where it came from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class DocumentChunk:
    text: str
    source: str
    chunk_id: str
    metadata: dict | None = None


def _sentences(text: str) -> list[str]:
    """Split on sentence boundaries, keeping the punctuation."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split ``text`` into overlapping chunks.

    - Empty / whitespace-only text yields no chunks.
    - A single sentence longer than ``chunk_size`` is hard-split.
    - Overlap is taken from the tail of the previous chunk so context
      is not lost at a boundary.
    """
    if not text or not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    # First split on blank lines (paragraphs), then on sentences.
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
        else:
            units.extend(_sentences(paragraph))

    chunks: list[DocumentChunk] = []
    current = ""
    for unit in units:
        # Hard-split an over-long unit.
        while len(unit) > chunk_size:
            piece, unit = unit[:chunk_size], unit[chunk_size:]
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.append(piece.strip())
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            # Carry overlap forward: last `chunk_overlap` chars of the
            # finished chunk, so the next chunk keeps local context.
            overlap = current[-chunk_overlap:] if current else ""
            current = f"{overlap} {unit}".strip() if overlap else unit
            if len(current) > chunk_size:
                chunks.append(current.strip())
                current = ""
    if current:
        chunks.append(current.strip())

    return [
        DocumentChunk(
            text=c,
            source=source,
            chunk_id=f"{source}#{i}",
            metadata={"source": source, "chunk_index": i},
        )
        for i, c in enumerate(chunks)
        if c.strip()
    ]
