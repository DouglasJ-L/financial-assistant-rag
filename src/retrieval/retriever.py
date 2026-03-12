from typing import Any, Dict, List, Optional

from src.retrieval.vector_store import RetrievedChunk, VectorStore


class Retriever:
    def __init__(self, vector_store: VectorStore, default_top_k: int = 4):
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedChunk]:
        return self.vector_store.query(
            query_text=query,
            top_k=top_k or self.default_top_k,
            filters=filters,
        )
