"""Hybrid retrieval: vector search and keyword search, merged with reciprocal rank fusion."""

from .embeddings import Embedder
from .store.base import Hit, VectorStore


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int, c: int = 60) -> list[Hit]:
    """Score each chunk by sum(1 / (c + rank)) over the rankings it appears in.

    RRF only needs ranks, so it can combine cosine similarities and BM25 scores that are on different scales.
    """
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (c + rank)
            best.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:k]
    return [Hit(best[c_].chunk_id, best[c_].document_id, best[c_].title, best[c_].text, scores[c_]) for c_ in ordered]


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, candidates: int = 20):
        self.store, self.embedder, self.candidates = store, embedder, candidates

    def search(self, query: str, k: int, mode: str = "hybrid") -> list[Hit]:
        if mode == "keyword":
            return self.store.keyword_search(query, k)
        vector_hits = self.store.vector_search(self.embedder.embed([query])[0], self.candidates)
        if mode == "vector":
            return vector_hits[:k]
        keyword_hits = self.store.keyword_search(query, self.candidates)
        return reciprocal_rank_fusion([vector_hits, keyword_hits], k)
