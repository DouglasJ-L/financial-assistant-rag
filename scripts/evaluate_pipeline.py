import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.pipeline import FinancialRAGPipeline
from src.evaluation.evaluator import evaluate_question_set
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAG-only vs RAG+tools on benchmark questions.")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--benchmark-path", default="evaluation/benchmark_questions.json")
    parser.add_argument("--output-path", default="data/processed/eval_results.json")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--dim", type=int, default=768)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    store = VectorStore.load(args.index_dir, embedder=HashingEmbedder(dim=args.dim))
    retriever = Retriever(store, default_top_k=args.top_k)
    pipeline = FinancialRAGPipeline(retriever)

    results = evaluate_question_set(pipeline=pipeline, benchmark=benchmark, top_k=args.top_k)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Evaluation complete.")
    print(json.dumps(results["summary"], indent=2))
    print(f"Detailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
