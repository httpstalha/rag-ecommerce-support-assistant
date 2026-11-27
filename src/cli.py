"""Command-line interface.

Usage:
    python -m src.cli ingest
    python -m src.cli ask "What is the return policy?"
    python -m src.cli ask "Do you offer COD?" --top-k 3 --json
"""
from __future__ import annotations

import argparse
import json
import sys

from .rag.pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="novamart-rag",
        description="NovaMart RAG support assistant (CLI)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Build the vector index from data/docs")
    p_ingest.add_argument("--docs-dir", default=None)

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=None)
    p_ask.add_argument("--json", action="store_true", help="Print raw JSON")

    args = parser.parse_args(argv)
    pipeline = RAGPipeline(top_k=args.top_k) if getattr(args, "top_k", None) else RAGPipeline()

    if args.command == "ingest":
        result = pipeline.ingest(docs_dir=args.docs_dir)
        print(json.dumps(result, indent=2))
        return 0

    answer = pipeline.ask(args.question)
    if args.json:
        print(json.dumps({
            "answer": answer.answer,
            "citations": [
                {"source": c.source, "snippet": c.snippet, "score": c.score}
                for c in answer.citations
            ],
            "provider": answer.provider,
            "embedder": answer.embedder,
            "retrieved_count": answer.retrieved_count,
        }, indent=2))
    else:
        print(f"\nAnswer ({answer.provider} / {answer.embedder}):\n{answer.answer}\n")
        if answer.citations:
            print("Sources:")
            for c in answer.citations:
                print(f"  - {c.source} (score {c.score}): {c.snippet[:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
