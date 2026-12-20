"""Postgres store: pgvector HNSW index for vectors, built-in full-text search for keywords."""

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from .base import DocumentInfo, Hit

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id          text PRIMARY KEY,
    document_id text NOT NULL,
    title       text NOT NULL,
    position    int  NOT NULL,
    body        text NOT NULL,
    embedding   vector({dim}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
"""


class PgVectorStore:
    def __init__(self, url: str, dim: int):
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(SCHEMA.format(dim=int(dim)))
        self.pool = ConnectionPool(url, min_size=1, max_size=5, configure=register_vector, open=True)

    def add(self, document_id, title, texts, vectors):
        with self.pool.connection() as conn, conn.cursor() as cur:
            rows = [
                (f"{document_id}:{i}", document_id, title, i, text, np.asarray(vec))
                for i, (text, vec) in enumerate(zip(texts, vectors, strict=True))
            ]
            cur.executemany(
                "INSERT INTO chunks (id, document_id, title, position, body, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                rows,
            )

    @staticmethod
    def _hits(rows) -> list[Hit]:
        return [Hit(r[0], r[1], r[2], r[3], float(r[4])) for r in rows]

    def vector_search(self, query, k):
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, document_id, title, body, 1 - (embedding <=> %s) AS score "
                "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
                (np.asarray(query), np.asarray(query), k),
            ).fetchall()
        return self._hits(rows)

    def keyword_search(self, query, k):
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, document_id, title, body, ts_rank(tsv, q) AS score "
                "FROM chunks, websearch_to_tsquery('english', %s) q WHERE tsv @@ q "
                "ORDER BY score DESC LIMIT %s",
                (query, k),
            ).fetchall()
        return self._hits(rows)

    def list_documents(self):
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT document_id, min(title), count(*) FROM chunks GROUP BY document_id ORDER BY 2"
            ).fetchall()
        return [DocumentInfo(*r) for r in rows]

    def delete(self, document_id):
        with self.pool.connection() as conn:
            return conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,)).rowcount > 0
