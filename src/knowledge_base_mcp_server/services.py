from dataclasses import dataclass

from knowledge_base_mcp_server import llm as llm_factory
from knowledge_base_mcp_server.config import Settings
from knowledge_base_mcp_server.ingestion.chunking import StructureChunker
from knowledge_base_mcp_server.ingestion.enrichment import Enricher
from knowledge_base_mcp_server.ingestion.pipeline import IngestionPipeline
from knowledge_base_mcp_server.jobs import JobRunner
from knowledge_base_mcp_server.retrieval.graph import RetrievalAgent
from knowledge_base_mcp_server.retrieval.rerank import build_reranker
from knowledge_base_mcp_server.retrieval.retriever import HybridRetriever
from knowledge_base_mcp_server.storage.lancedb_store import LanceDBStore
from knowledge_base_mcp_server.storage.registry import Registry


@dataclass
class Services:
    settings: Settings
    registry: Registry
    store: LanceDBStore
    pipeline: IngestionPipeline
    retriever: HybridRetriever
    agent: RetrievalAgent
    jobs: JobRunner

    async def close(self) -> None:
        await self.jobs.shutdown()
        await self.store.close()
        self.registry.close()


async def build_services(settings: Settings) -> Services:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(settings.registry_path)
    registry.fail_interrupted_jobs()

    store = await LanceDBStore.open(
        settings.vector_store_path, settings.table_name, settings.embedding_dim
    )

    chat = llm_factory.chat_model(settings)
    embeddings = llm_factory.embeddings(settings)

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
        enricher=enricher,
        chunker=chunker,
        embedding_model=settings.embedding_model,
        near_dup_threshold=settings.near_dup_threshold,
        image_dir=settings.data_dir / "images" if settings.caption_images else None,
    )
    retriever = HybridRetriever(
        store,
        embeddings,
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
    )
    return Services(
        settings=settings,
        registry=registry,
        store=store,
        pipeline=pipeline,
        retriever=retriever,
        agent=agent,
        jobs=JobRunner(registry, pipeline),
    )
