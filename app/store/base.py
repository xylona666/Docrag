from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    document_id: str
    title: str
    text: str
    score: float


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    title: str
    chunks: int


class VectorStore(Protocol):
    def add(self, document_id: str, title: str, texts: list[str], vectors: np.ndarray) -> None: ...
    def vector_search(self, query: np.ndarray, k: int) -> list[Hit]: ...
    def keyword_search(self, query: str, k: int) -> list[Hit]: ...
    def list_documents(self) -> list[DocumentInfo]: ...
    def delete(self, document_id: str) -> bool: ...
