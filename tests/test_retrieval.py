import numpy as np

from app.embeddings import HashingEmbedder
from app.retrieval import Retriever, reciprocal_rank_fusion
from app.store import Hit, InMemoryStore


def hit(cid):
    return Hit(cid, "d", "t", "x", 0.0)


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[hit("a"), hit("b"), hit("c")], [hit("b"), hit("c"), hit("a")]], k=3)
    assert fused[0].chunk_id == "b"


def test_rrf_keeps_items_from_either_list():
    fused = reciprocal_rank_fusion([[hit("a")], [hit("z")]], k=5)
    assert {h.chunk_id for h in fused} == {"a", "z"}


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(64)
    v1, v2 = e.embed(["the battery charges in four hours"]), e.embed(["the battery charges in four hours"])
    assert np.allclose(v1, v2)
    assert np.isclose(np.linalg.norm(v1[0]), 1.0)


def make_retriever():
    e, s = HashingEmbedder(256), InMemoryStore()
    docs = {
        "battery": "Charge the battery at room temperature. A full charge takes about four hours.",
        "returns": "Items can be returned within 30 days of delivery for a refund.",
        "shipping": "Express shipping costs 25 dollars and arrives in two days.",
    }
    for doc_id, text in docs.items():
        s.add(doc_id, doc_id, [text], e.embed([text]))
    return Retriever(s, e), s


def test_each_mode_finds_the_right_document():
    r, _ = make_retriever()
    for mode in ("vector", "keyword", "hybrid"):
        assert r.search("how long does the battery take to charge", 1, mode)[0].document_id == "battery", mode


def test_bm25_ignores_documents_without_query_terms():
    _, s = make_retriever()
    assert [h.document_id for h in s.keyword_search("refund", 5)] == ["returns"]


def test_delete_removes_chunks_from_both_indexes():
    r, s = make_retriever()
    assert s.delete("battery")
    assert all(h.document_id != "battery" for h in r.search("battery charge", 5, "hybrid"))
    assert not s.delete("battery")
