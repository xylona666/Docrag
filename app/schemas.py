from typing import Literal

from pydantic import BaseModel, Field


class IngestText(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)


class IngestResult(BaseModel):
    document_id: str
    title: str
    chunks: int


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class Source(BaseModel):
    n: int
    document_id: str
    title: str
    text: str
    score: float


class Answer(BaseModel):
    answer: str
    sources: list[Source]


class DocumentOut(BaseModel):
    id: str
    title: str
    chunks: int
