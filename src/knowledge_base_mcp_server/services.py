import logging
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient

from knowledge_base_mcp_server import llm as llm_factory
from knowledge_base_mcp_server.config import Settings
from knowledge_base_mcp_server.ingestion.chunking import StructureChunker
from knowledge_base_mcp_server.ingestion.enrichment import Enricher
from knowledge_base_mcp_server.ingestion.pipeline import IngestionPipeline
from knowledge_base_mcp_server.jobs import JobRunner
from knowledge_base_mcp_server.retrieval.graph import RetrievalAgent
from knowledge_base_mcp_server.retrieval.rerank import build_reranker
from knowledge_base_mcp_server.retrieval.retriever import HybridRetriever
from knowledge_base_mcp_server.storage.qdrant_store import QdrantStore, SparseEncoder
from knowledge_base_mcp_server.storage.registry import Registry

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    registry: Registry
    qdrant: AsyncQdrantClient
    store: QdrantStore
    pipeline: IngestionPipeline
    retriever: HybridRetriever
    agent: RetrievalAgent
    jobs: JobRunner
    graph: Any | None = None

    async def close(self) -> None:
        await self.jobs.shutdown()
        if self.graph is not None:
            await self.graph.close()
        await self.qdrant.close()
        self.registry.close()


def build_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """Remote/cloud Qdrant when KB_QDRANT_URL is set, otherwise an embedded on-disk store."""
    if settings.qdrant_url:
        return AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return AsyncQdrantClient(path=str(settings.qdrant_path))


async def build_services(settings: Settings) -> Services:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(settings.registry_path)
    registry.fail_interrupted_jobs()

    qdrant = build_qdrant_client(settings)
    store = QdrantStore(qdrant, settings.collection, settings.embedding_dim)
    await store.ensure_collection()

    chat = llm_factory.chat_model(settings)
    embeddings = llm_factory.embeddings(settings)
    sparse = SparseEncoder(settings.sparse_model)

    graph = None
    if settings.graph_enabled:
        from knowledge_base_mcp_server.storage.graph_store import Neo4jGraphStore

        graph = Neo4jGraphStore(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password, registry.aliases
        )
        try:
            await graph.init()
        except Exception as exc:
            log.warning("Neo4j unavailable, continuing without the concept graph: %s", exc)
            await graph.close()
            graph = None

    chunker = StructureChunker(
        min_tokens=settings.min_tokens,
        max_tokens=settings.max_tokens,
        embedder=embeddings.embed_documents,
        breakpoint_percentile=settings.semantic_breakpoint_percentile,
        transcript_min_seconds=settings.transcript_min_seconds,
        transcript_max_seconds=settings.transcript_max_seconds,
    )
    enricher = Enricher(
        llm=chat,
        cache=registry,
        aliases=registry.aliases,
        vision=llm_factory.vision_model(settings) if settings.caption_images else None,
        restore_punctuation=settings.restore_transcript_punctuation,
    )
    pipeline = IngestionPipeline(
        registry=registry,
        store=store,
        embeddings=embeddings,
        sparse=sparse,
        enricher=enricher,
        chunker=chunker,
        embedding_model=settings.embedding_model,
        near_dup_threshold=settings.near_dup_threshold,
        graph=graph,
        image_dir=settings.data_dir / "images" if settings.caption_images else None,
    )
    retriever = HybridRetriever(
        store,
        embeddings,
        sparse,
        reranker=build_reranker(settings.rerank_enabled, settings.reranker_model, chat),
        aliases=registry.aliases,
        candidate_k=settings.candidate_k,
    )
    agent = RetrievalAgent(
        chat,
        retriever,
        known_domains=settings.domains,
        min_relevant=settings.min_relevant,
        max_retries=settings.max_retries,
        concept_expander=graph,
    )
    return Services(
        settings=settings,
        registry=registry,
        qdrant=qdrant,
        store=store,
        pipeline=pipeline,
        retriever=retriever,
        agent=agent,
        jobs=JobRunner(registry, pipeline),
        graph=graph,
    )
