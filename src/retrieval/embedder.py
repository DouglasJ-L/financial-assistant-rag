import hashlib
import re
from typing import Iterable, List

import numpy as np


class HashingEmbedder:
    """
    Lightweight deterministic text embedder.
    Uses hashed bag-of-words vectors with L2 normalization.
    """

    def __init__(self, dim: int = 768):
        if dim <= 0:
            raise ValueError("Embedding dimension must be > 0.")
        self.dim = dim

    @staticmethod
    def tokenize(text: str) -> List[str]:
        if not text:
            return []
        return re.findall(r"[A-Za-z0-9$%\.]+", text.lower())

    def _token_index(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.dim

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in self.tokenize(text):
            vec[self._token_index(token)] += 1.0

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        vectors = [self.embed_text(t) for t in texts]
        if not vectors:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack(vectors).astype(np.float32)
