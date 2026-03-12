import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.pipeline import FinancialRAGPipeline
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a RAG query with citations.")
    parser.add_argument("--question", required=True, help="User question")
    parser.add_argument("--ticker", default="MSFT")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Run rag_only vs rag_plus_tools")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    store = VectorStore.load(args.index_dir, embedder=HashingEmbedder(dim=args.dim))
    retriever = Retriever(store, default_top_k=args.top_k)
    pipeline = FinancialRAGPipeline(retriever)

    if args.compare:
        result = pipeline.compare_modes(
            question=args.question,
            ticker=args.ticker,
            top_k=args.top_k,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    result = pipeline.ask(
        question=args.question,
        ticker=args.ticker,
        top_k=args.top_k,
        use_tools=not args.no_tools,
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
