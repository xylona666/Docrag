# docrag

[![ci](https://github.com/xylona666/docrag/actions/workflows/ci.yml/badge.svg)](https://github.com/xylona666/docrag/actions/workflows/ci.yml)

A small **retrieval-augmented generation (RAG) service**. Upload documents, ask questions, get answers with numbered citations back to the passages they came from.

It runs with **no API key at all** (offline embeddings + extractive answers) and switches to OpenAI embeddings and an LLM when a key is set. Storage is either in-memory or **Postgres + pgvector**.

## How a question is answered
```
question ──► embed ──► pgvector HNSW (cosine) ──┐
        └──────────► Postgres full-text search    ┴─► reciprocal rank fusion ─► top-k chunks ─► LLM with [n] citations
```
1. **Ingest** — text, Markdown or PDF is split into ~800-character chunks with overlap, keeping paragraphs and sentences whole where possible, then embedded and stored.
2. **Hybrid retrieval** — vector search catches paraphrases ("send a bike back" ≈ "return"), keyword search catches exact terms (part names, numbers). The two rankings are merged with **reciprocal rank fusion**, which only uses ranks, so cosine scores and text-search scores never need to be put on the same scale.
3. **Grounded answer** — the LLM sees only the retrieved chunks, is told to cite them as `[1]`, `[2]`, and to say "I don't know" when they don't contain the answer.

## Measured, not guessed
`eval/` holds 20 questions about the sample knowledge base in `sample_docs/`, each labelled with the document that answers it. `python -m eval.run_eval` reports how often that document comes back:

| Retrieval mode | hit@3 | MRR |
|---|---|---|
| keyword (BM25) | 0.95 | 0.93 |
| vector (offline hashing embedder) | 0.85 | 0.76 |
| hybrid (RRF) | 0.90 | 0.80 |

With the offline embedder, vectors only capture word overlap, so plain keyword search wins on this small set. That is exactly why the service measures retrieval instead of assuming hybrid is better; run the same script with `EMBEDDER=openai` to compare with real semantic embeddings. CI runs the evaluation on every push and fails if hybrid hit@3 drops below 0.8.

## API
| Method | Path | |
|---|---|---|
| `POST` | `/documents` | `{ "title", "text" }` → `{ document_id, chunks }` |
| `POST` | `/documents/upload` | multipart file: `.pdf`, `.md`, `.txt` (≤ 10 MB) |
| `GET` | `/documents` | list documents and chunk counts |
| `DELETE` | `/documents/{id}` | remove a document and its chunks |
| `POST` | `/query` | `{ "question", "k": 5, "mode": "hybrid" \| "vector" \| "keyword" }` → `{ answer, sources[] }` |

Interactive docs at `http://localhost:8000/docs`.

## Run it
```bash
# Option A — Docker (Postgres + pgvector + API)
cp .env.example .env              # optional: add OPENAI_API_KEY
docker compose up --build
python scripts/seed.py            # load sample_docs/

# Option B — local, everything in memory
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```
```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "Which way do I turn the left pedal to tighten it?"}'
```

## Project layout
```
app/chunking.py        paragraph- and sentence-aware chunking with overlap
app/embeddings.py      OpenAI embedder + offline feature-hashing embedder
app/store/             InMemoryStore (NumPy + BM25) and PgVectorStore (HNSW + tsvector), same interface
app/retrieval.py       vector / keyword / hybrid search, reciprocal rank fusion
app/llm.py             grounded prompt with citations; extractive fallback without a key
app/main.py            FastAPI routes
eval/                  labelled questions + retrieval metrics
tests/                 unit + API tests; pgvector tests run against a real Postgres in CI
```

## Design notes
- **One interface, two stores.** Tests and quick demos use the in-memory store; production uses pgvector. Both are exercised in CI, so they can't drift apart.
- **HNSW index** on the embedding column keeps vector search fast as the corpus grows; a GIN index on a generated `tsvector` column does the same for keywords.
- **Works offline.** No key → deterministic hashing embeddings and extractive answers, which also makes the tests fast and free.
- **Changing embedding size** (e.g. 256 → 1536 for OpenAI) needs a fresh `chunks` table, because a pgvector column has a fixed dimension.

## Tech stack
Python · FastAPI · PostgreSQL · pgvector · OpenAI API · NumPy · Docker Compose · pytest · Ruff · GitHub Actions
