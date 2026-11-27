"""Retrieval evaluation for the NovaMart RAG assistant.

Metrics:
- retrieval hit-rate: fraction of questions whose expected source is in
  the top-k retrieved chunks
- citation coverage: fraction of questions that produced at least one
  citation (i.e. the assistant did not have to say "I don't know")

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --top-k 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.pipeline import RAGPipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--questions", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    questions_path = Path(args.questions or root / "eval" / "eval_questions.json")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    pipeline = RAGPipeline(top_k=args.top_k)
    pipeline.ensure_loaded()
    assert pipeline.retriever is not None

    hits = 0
    cited = 0
    rows = []
    for item in questions:
        retrieved = pipeline.retriever.retrieve(item["question"], k=args.top_k)
        sources = [r.source for r in retrieved]
        hit = item["expected_source"] in sources
        hits += int(hit)
        answer = pipeline.ask(item["question"])
        cited += int(bool(answer.citations))
        rows.append({
            "question": item["question"],
            "expected_source": item["expected_source"],
            "retrieved_sources": sources,
            "hit": hit,
            "citations": len(answer.citations),
        })

    total = len(questions)
    report = {
        "total_questions": total,
        "top_k": args.top_k,
        "embedder": pipeline.embedder.kind,
        "retrieval_hit_rate": round(hits / total, 3) if total else 0.0,
        "citation_coverage": round(cited / total, 3) if total else 0.0,
        "hits": hits,
        "cited": cited,
        "rows": rows,
    }
    out_path = root / "eval" / "results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    for row in rows:
        mark = "✓" if row["hit"] else "✗"
        print(f"{mark} {row['question']}  → expected {row['expected_source']}, "
              f"got {row['retrieved_sources']}")
    print(f"\nResults written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
