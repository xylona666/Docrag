"""Text embedders. All return L2-normalised float32 vectors."""

import hashlib
import re
from itertools import pairwise
from typing import Protocol

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    """Feature hashing of words and word bigrams. No model download, no API key.

    It only captures word overlap, not meaning — good for tests and offline demos.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            for feature in tokens + [f"{a} {b}" for a, b in pairwise(tokens)]:
                col, sign = self._bucket(feature)
                out[row, col] += sign
        return _normalise(out)


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, dim: int):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 128):  # stay well under the request size limit
            resp = self.client.embeddings.create(model=self.model, input=texts[start:start + 128], dimensions=self.dim)
            vectors.extend(d.embedding for d in resp.data)
        return _normalise(np.asarray(vectors, dtype=np.float32))
