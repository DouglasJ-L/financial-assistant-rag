import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.retrieval.embedder import HashingEmbedder


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    ticker: str
    company: str
    doc_type: str
    date: str
    title: str
    section: str
    text: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VectorStore:
    def __init__(self, embedder: Optional[HashingEmbedder] = None):
        self.embedder = embedder or HashingEmbedder()
        self.embeddings = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self.chunks: List[Dict[str, Any]] = []

    @property
    def size(self) -> int:
        return len(self.chunks)

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        self.chunks = chunks
        self.embeddings = self.embedder.embed_texts(chunk["text"] for chunk in chunks)

    def save(self, index_dir: str) -> None:
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        np.save(out_dir / "embeddings.npy", self.embeddings)

        with open(out_dir / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)

        meta = {
            "vector_count": int(self.embeddings.shape[0]),
            "dim": int(self.embeddings.shape[1]) if self.embeddings.size else self.embedder.dim,
            "embedder": "hashing_bow_v1",
        }
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, index_dir: str, embedder: Optional[HashingEmbedder] = None) -> "VectorStore":
        in_dir = Path(index_dir)
        store = cls(embedder=embedder)

        embeddings_path = in_dir / "embeddings.npy"
        chunks_path = in_dir / "chunks.json"

        if not embeddings_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Missing index files in {index_dir}. Expected embeddings.npy and chunks.json."
            )

        store.embeddings = np.load(embeddings_path).astype(np.float32)
        with open(chunks_path, "r", encoding="utf-8") as f:
            store.chunks = json.load(f)

        if store.embeddings.shape[0] != len(store.chunks):
            raise ValueError("Embeddings/chunks size mismatch in loaded index.")

        return store

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedChunk]:
        if self.size == 0:
            return []
        if top_k <= 0:
            return []

        q_vec = self.embedder.embed_text(query_text)

        candidate_indices = np.arange(self.size)
        if filters:
            keep = []
            for i, chunk in enumerate(self.chunks):
                matched = True
                for k, v in filters.items():
                    if v is None:
                        continue
                    if chunk.get(k) != v:
                        matched = False
                        break
                if matched:
                    keep.append(i)
            candidate_indices = np.array(keep, dtype=np.int64)

        if candidate_indices.size == 0:
            return []

        candidates = self.embeddings[candidate_indices]
        scores = candidates @ q_vec

        k = min(top_k, scores.shape[0])
        top_local = np.argsort(-scores)[:k]
        top_global = candidate_indices[top_local]

        out: List[RetrievedChunk] = []
        for local_i, idx in zip(top_local, top_global):
            raw = self.chunks[int(idx)]
            out.append(
                RetrievedChunk(
                    chunk_id=raw.get("chunk_id", ""),
                    doc_id=raw.get("doc_id", ""),
                    ticker=raw.get("ticker", ""),
                    company=raw.get("company", ""),
                    doc_type=raw.get("doc_type", ""),
                    date=raw.get("date", ""),
                    title=raw.get("title", ""),
                    section=raw.get("section", ""),
                    text=raw.get("text", ""),
                    score=float(scores[int(local_i)]),
                )
            )
        return out
