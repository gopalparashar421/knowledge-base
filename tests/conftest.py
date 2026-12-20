import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from knowledge_base_mcp_server.ingestion.chunking import StructureChunker
from knowledge_base_mcp_server.ingestion.enrichment import Enricher
from knowledge_base_mcp_server.ingestion.pipeline import IngestionPipeline
from knowledge_base_mcp_server.storage.lancedb_store import LanceDBStore
from knowledge_base_mcp_server.storage.registry import Registry

DIM = 32


@pytest.fixture
def registry(tmp_path) -> Registry:
    reg = Registry(tmp_path / "registry.sqlite3")
    yield reg
    reg.close()


@pytest.fixture
async def store(tmp_path) -> LanceDBStore:
    s = await LanceDBStore.open(tmp_path / "lancedb", "test_chunks", DIM)
    yield s
    await s.close()


@pytest.fixture
def embeddings() -> DeterministicFakeEmbedding:
    return DeterministicFakeEmbedding(size=DIM)


@pytest.fixture
def pipeline(registry, store, embeddings) -> IngestionPipeline:
    return IngestionPipeline(
        registry=registry,
        store=store,
        embeddings=embeddings,
        enricher=Enricher(llm=None, cache=registry),
        chunker=StructureChunker(min_tokens=40, max_tokens=200),
        embedding_model="fake",
    )
