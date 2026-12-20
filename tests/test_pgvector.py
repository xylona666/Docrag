"""Runs only when TEST_DATABASE_URL points at a Postgres with pgvector (CI starts one)."""
import os
import uuid

import pytest

from app.embeddings import HashingEmbedder

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


def test_pgvector_store_round_trip():
    from app.store.pgvector import PgVectorStore

    e = HashingEmbedder(64)
    store = PgVectorStore(URL, 64)
    doc = uuid.uuid4().hex
    texts = ["Charge the battery for four hours.", "Returns are accepted within 30 days."]
    store.add(doc, "kb", texts, e.embed(texts))

    assert store.vector_search(e.embed(["battery charge hours"])[0], 1)[0].text == texts[0]
    assert store.keyword_search("returns accepted", 5)[0].text == texts[1]
    assert any(d.id == doc and d.chunks == 2 for d in store.list_documents())
    assert store.delete(doc)
    assert not store.delete(doc)
