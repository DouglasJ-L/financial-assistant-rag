import os
import sys
import argparse
import json
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ingestion.loaders import load_company_documents
from src.ingestion.cleaners import clean_text
from src.ingestion.chunker import chunk_document
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.vector_store import VectorStore

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest, chunk, and index company documents.")
    parser.add_argument("--raw-dir", default="data/raw/msft", help="Directory containing raw .txt docs.")
    parser.add_argument("--processed-dir", default="data/processed", help="Output directory for processed JSON.")
    parser.add_argument("--index-dir", default="data/index", help="Output directory for vector index files.")
    parser.add_argument("--chunk-size", type=int, default=300, help="Chunk size in words.")
    parser.add_argument("--overlap", type=int, default=50, help="Chunk overlap in words.")
    parser.add_argument("--dim", type=int, default=768, help="Embedding dimension for hashing embedder.")
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="If set, skip vector index build step.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    index_dir = Path(args.index_dir)

    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading documents from: {raw_dir}")
    documents = load_company_documents(str(raw_dir))
    print(f"Loaded {len(documents)} raw documents.")

    cleaned_documents = []
    all_chunks = []

    for doc in documents:
        doc.text = clean_text(doc.text)
        cleaned_documents.append(doc)

        chunks = chunk_document(doc, chunk_size=args.chunk_size, overlap=args.overlap)
        all_chunks.extend(chunks)

        print(f"- {doc.doc_id}: {len(chunks)} chunks")

    documents_out = [doc.to_dict() for doc in cleaned_documents]
    chunks_out = [chunk.to_dict() for chunk in all_chunks]

    with open(processed_dir / "documents.json", "w", encoding="utf-8") as f:
        json.dump(documents_out, f, indent=2, ensure_ascii=False)

    with open(processed_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks_out, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(documents_out)} documents to {processed_dir / 'documents.json'}")
    print(f"Saved {len(chunks_out)} chunks to {processed_dir / 'chunks.json'}")

    if args.skip_index:
        print("\nSkipping index build (--skip-index set).")
        return

    embedder = HashingEmbedder(dim=args.dim)
    store = VectorStore(embedder=embedder)
    store.build(chunks_out)
    store.save(str(index_dir))

    print(f"Built vector index with {store.size} chunks")
    print(f"Saved index files to: {index_dir}")

if __name__ == "__main__":
    main()
