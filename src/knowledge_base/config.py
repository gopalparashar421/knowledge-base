from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DOMAINS = [
    "machine-learning",
    "deep-learning",
    "optimization",
    "quant-finance",
    "delta-exchange-api",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KB_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3:8b"
    embedding_model: str = "bge-m3"
    embedding_dim: int = 1024
    vision_model: str = "qwen2.5vl:7b"
    caption_images: bool = False
    restore_transcript_punctuation: bool = False
    llm_temperature: float = 0.0
    llm_num_ctx: int = 8192

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection: str = "kb_chunks"
    sparse_model: str = "Qdrant/bm25"

    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_enabled: bool = True

    graph_enabled: bool = False
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "knowledge-base"

    domains: list[str] = Field(default_factory=lambda: list(DEFAULT_DOMAINS))

    min_tokens: int = 50
    max_tokens: int = 450
    transcript_min_seconds: float = 60.0
    transcript_max_seconds: float = 180.0
    semantic_breakpoint_percentile: float = 90.0
    near_dup_threshold: float = 0.9

    candidate_k: int = 40
    top_k: int = 8
    min_relevant: int = 2
    max_retries: int = 2

    server_host: str = "0.0.0.0"
    server_port: int = 8000
    transport: str = "stdio"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.sqlite3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
