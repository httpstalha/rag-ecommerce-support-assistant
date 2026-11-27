"""Document loaders for PDF, Markdown, TXT and CSV files.

Every loader returns plain text plus the file it came from, so citations
always point at a real source document.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    text: str
    source: str


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - exercised only with pypdf
        raise ImportError("pypdf is required to load PDF files") from exc
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _load_csv(path: Path) -> str:
    """Render each CSV row as a short, searchable product fact sheet."""
    lines: list[str] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            parts = [f"{k}: {v}" for k, v in row.items() if v not in (None, "")]
            if parts:
                lines.append(" | ".join(parts))
    return "\n".join(lines)


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = _load_pdf(path)
    elif suffix == ".csv":
        text = _load_csv(path)
    elif suffix in {".md", ".txt", ".markdown"}:
        text = path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix} ({path})")
    return Document(text=text, source=path.name)


def load_documents(docs_dir: str | Path) -> list[Document]:
    """Load every supported file under ``docs_dir``, sorted for determinism."""
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    supported = {".md", ".txt", ".markdown", ".pdf", ".csv"}
    docs: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            doc = load_file(path)
            if doc.text.strip():
                docs.append(doc)
    return docs
