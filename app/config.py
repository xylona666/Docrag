from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage: a Postgres URL uses pgvector; leave empty to keep everything in memory.
    database_url: str = ""

    # Embeddings: "openai" or "hashing" (offline, deterministic — used in tests and demos without a key).
    embedder: str = "hashing"
    embedding_dim: int = 256
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4.1-mini"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
