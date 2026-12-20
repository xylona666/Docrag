import pytest
from fastapi.testclient import TestClient

from app.embeddings import HashingEmbedder
from app.llm import ExtractiveGenerator
from app.main import app
from app.retrieval import Retriever
from app.store import InMemoryStore


@pytest.fixture
def client():
    embedder, store = HashingEmbedder(256), InMemoryStore()
    app.state.services = {"embedder": embedder, "store": store,
                          "retriever": Retriever(store, embedder), "generator": ExtractiveGenerator()}
    with TestClient(app) as c:
        yield c
    del app.state.services
