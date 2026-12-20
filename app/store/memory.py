"""In-process store: cosine similarity with NumPy and BM25 for keywords."""

import math
import threading
from collections import Counter

import numpy as np

from ..embeddings import tokenize
from .base import DocumentInfo, Hit


class InMemoryStore:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self._lock = threading.Lock()
        self._rows: list[dict] = []
        self._vectors: np.ndarray | None = None
        self.k1, self.b = k1, b

    def add(self, document_id, title, texts, vectors):
        with self._lock:
            for i, text in enumerate(texts):
                self._rows.append({
                    "chunk_id": f"{document_id}:{i}", "document_id": document_id, "title": title,
                    "text": text, "tf": Counter(tokenize(text)),
                })
            self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])

    def _hit(self, i: int, score: float) -> Hit:
        r = self._rows[i]
        return Hit(r["chunk_id"], r["document_id"], r["title"], r["text"], float(score))

    def vector_search(self, query, k):
        with self._lock:
            if self._vectors is None or not self._rows:
                return []
            scores = self._vectors @ query
            top = np.argsort(-scores)[:k]
            return [self._hit(int(i), scores[i]) for i in top]

    def keyword_search(self, query, k):
        terms = set(tokenize(query))
        with self._lock:
            n = len(self._rows)
            if not n or not terms:
                return []
            avg_len = sum(sum(r["tf"].values()) for r in self._rows) / n
            df = {t: sum(1 for r in self._rows if t in r["tf"]) for t in terms}
            scored = []
            for i, r in enumerate(self._rows):
                length = sum(r["tf"].values())
                score = 0.0
                for t in terms:
                    tf = r["tf"].get(t, 0)
                    if tf:
                        idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                        score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / avg_len))
                if score > 0:
                    scored.append((score, i))
            scored.sort(reverse=True)
            return [self._hit(i, s) for s, i in scored[:k]]

    def list_documents(self):
        with self._lock:
            counts: dict[tuple[str, str], int] = {}
            for r in self._rows:
                key = (r["document_id"], r["title"])
                counts[key] = counts.get(key, 0) + 1
            return [DocumentInfo(d, t, c) for (d, t), c in counts.items()]

    def delete(self, document_id):
        with self._lock:
            keep = [i for i, r in enumerate(self._rows) if r["document_id"] != document_id]
            if len(keep) == len(self._rows):
                return False
            self._rows = [self._rows[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else None
            return True
