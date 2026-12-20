import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import AsyncQdrantClient

from knowledge_base_mcp_server.ingestion.chunking import StructureChunker
from knowledge_base_mcp_server.ingestion.enrichment import Enricher
from knowledge_base_mcp_server.ingestion.pipeline import IngestionPipeline
from knowledge_base_mcp_server.storage.qdrant_store import QdrantStore, SparseEncoder
from knowledge_base_mcp_server.storage.registry import Registry

DIM = 32


@pytest.fixture(scope="session")
def sparse() -> SparseEncoder:
    return SparseEncoder()


@pytest.fixture
def registry(tmp_path) -> Registry:
    reg = Registry(tmp_path / "registry.sqlite3")
    yield reg
    reg.close()


@pytest.fixture
async def store() -> QdrantStore:
    client = AsyncQdrantClient(location=":memory:")
    s = QdrantStore(client, "test_chunks", DIM)
    await s.ensure_collection()
    yield s
    await client.close()


@pytest.fixture
def embeddings() -> DeterministicFakeEmbedding:
    return DeterministicFakeEmbedding(size=DIM)


@pytest.fixture
def pipeline(registry, store, embeddings, sparse) -> IngestionPipeline:
    return IngestionPipeline(
        registry=registry,
        store=store,
        embeddings=embeddings,
        sparse=sparse,
        enricher=Enricher(llm=None, cache=registry),
        chunker=StructureChunker(min_tokens=40, max_tokens=200),
        embedding_model="fake",
    )
