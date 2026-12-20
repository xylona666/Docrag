import io
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile

from .chunking import chunk_text
from .config import Settings, get_settings
from .embeddings import HashingEmbedder, OpenAIEmbedder
from .llm import ExtractiveGenerator, OpenAIGenerator
from .retrieval import Retriever
from .schemas import Answer, DocumentOut, IngestResult, IngestText, Query, Source
from .store import InMemoryStore

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def build_services(settings: Settings) -> dict:
    if settings.embedder == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("EMBEDDER=openai needs OPENAI_API_KEY")
        embedder = OpenAIEmbedder(settings.openai_api_key, settings.openai_embedding_model, settings.embedding_dim)
    else:
        embedder = HashingEmbedder(settings.embedding_dim)

    if settings.database_url:
        from .store.pgvector import PgVectorStore

        store = PgVectorStore(settings.database_url, settings.embedding_dim)
    else:
        store = InMemoryStore()

    generator = (OpenAIGenerator(settings.openai_api_key, settings.openai_chat_model)
                 if settings.openai_api_key else ExtractiveGenerator())
    return {"embedder": embedder, "store": store, "retriever": Retriever(store, embedder), "generator": generator}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "services"):  # tests may inject their own
        app.state.services = build_services(get_settings())
    yield


app = FastAPI(title="docrag", version="1.0.0", lifespan=lifespan)


def services(request: Request) -> dict:
    return request.app.state.services


Services = Annotated[dict, Depends(services)]


def ingest(svc: dict, title: str, text: str) -> IngestResult:
    settings = get_settings()
    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(422, "document has no text")
    texts = [c.text for c in chunks]
    doc_id = uuid.uuid4().hex[:12]
    svc["store"].add(doc_id, title, texts, svc["embedder"].embed(texts))
    return IngestResult(document_id=doc_id, title=title, chunks=len(texts))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents", response_model=IngestResult, status_code=201)
def add_text(body: IngestText, svc: Services):
    return ingest(svc, body.title, body.text)


@app.post("/documents/upload", response_model=IngestResult, status_code=201)
async def upload(file: UploadFile, svc: Services):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file larger than 10 MB")
    name = file.filename or "upload"
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        text = "\n\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    elif name.lower().endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="replace")
    else:
        raise HTTPException(415, "supported types: .pdf, .md, .txt")
    return ingest(svc, name, text)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(svc: Services):
    return [DocumentOut(id=d.id, title=d.title, chunks=d.chunks) for d in svc["store"].list_documents()]


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, svc: Services):
    if not svc["store"].delete(document_id):
        raise HTTPException(404, "document not found")


@app.post("/query", response_model=Answer)
def query(body: Query, svc: Services):
    hits = svc["retriever"].search(body.question, body.k, body.mode)
    return Answer(
        answer=svc["generator"].answer(body.question, hits),
        sources=[Source(n=i, document_id=h.document_id, title=h.title, text=h.text, score=h.score)
                 for i, h in enumerate(hits, start=1)],
    )
