import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.retrieval.embedder import HashingEmbedder
from src.retrieval.vector_store import VectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build vector index from processed chunks.")
    parser.add_argument("--chunks-path", default="data/processed/chunks.json")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--dim", type=int, default=768)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunks_path = Path(args.chunks_path)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embedder = HashingEmbedder(dim=args.dim)
    store = VectorStore(embedder=embedder)
    store.build(chunks)
    store.save(args.index_dir)

    print(f"Indexed {store.size} chunks")
    print(f"Index saved to: {args.index_dir}")


if __name__ == "__main__":
    main()
