import asyncio
import hashlib
import logging
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol, TypedDict

from langchain_core.embeddings import Embeddings
from langgraph.graph import END, START, StateGraph

from knowledge_base_mcp_server.ingestion.chunking import StructureChunker, make_doc_id
from knowledge_base_mcp_server.ingestion.cleaning import clean_pages
from knowledge_base_mcp_server.ingestion.dedup import (
    NearDuplicateIndex,
    from_bytes,
    minhash,
    to_bytes,
)
from knowledge_base_mcp_server.ingestion.enrichment import Enricher
from knowledge_base_mcp_server.ingestion.loaders import load_source
from knowledge_base_mcp_server.ingestion.tags import tags_search_text
from knowledge_base_mcp_server.models import Chunk, DocumentStatus, LoadedDocument
from knowledge_base_mcp_server.storage.qdrant_store import QdrantStore, SparseEncoder
from knowledge_base_mcp_server.storage.registry import Registry

log = logging.getLogger(__name__)

StageCallback = Callable[[str], Awaitable[None]]


class GraphSink(Protocol):
    async def sync_document(self, doc_id: str, document_name: str, chunks: list[Chunk]) -> None: ...
    async def delete_document(self, doc_id: str) -> None: ...


class IngestState(TypedDict, total=False):
    source: str
    domains: list[str]
    user_tags: list[str]
    force: bool
    doc: LoadedDocument
    doc_id: str
    doc_hash: str
    skipped: bool
    chunks: list[Chunk]
    minhashes: dict[str, bytes]
    dropped_exact: int
    dropped_near: int
    fallbacks: list[str]


def document_hash(doc: LoadedDocument) -> str:
    h = hashlib.sha256()
    for page in doc.pages:
        h.update(page.markdown.encode())
    for seg in doc.segments:
        h.update(f"{seg.start:.2f}{seg.text}".encode())
    for chapter in doc.chapters:
        h.update(f"{chapter.start}{chapter.title}".encode())
    return h.hexdigest()


def _relink(chunks: list[Chunk]) -> None:
    ids = {c.chunk_id for c in chunks}
    for i, c in enumerate(chunks):
        c.prev_id = chunks[i - 1].chunk_id if i > 0 else None
        c.next_id = chunks[i + 1].chunk_id if i + 1 < len(chunks) else None
        if c.parent_id not in ids:
            c.parent_id = None


class IngestionPipeline:
    def __init__(
        self,
        registry: Registry,
        store: QdrantStore,
        embeddings: Embeddings,
        sparse: SparseEncoder,
        enricher: Enricher,
        chunker: StructureChunker,
        embedding_model: str,
        near_dup_threshold: float = 0.9,
        graph: GraphSink | None = None,
        image_dir: Path | None = None,
    ):
        self.registry = registry
        self.store = store
        self.embeddings = embeddings
        self.sparse = sparse
        self.enricher = enricher
        self.chunker = chunker
        self.embedding_model = embedding_model
        self.near_dup_threshold = near_dup_threshold
        self.graph_sink = graph
        self.image_dir = image_dir
        self._on_stage: StageCallback | None = None
        self.app = self._build()

    def _build(self):
        g = StateGraph(IngestState)
        g.add_node("load", self._load)
        g.add_node("clean", self._clean)
        g.add_node("chunk", self._chunk)
        g.add_node("enrich", self._enrich)
        g.add_node("dedup", self._dedup)
        g.add_node("index", self._index)
        g.add_node("graph_sync", self._graph_sync)
        g.add_edge(START, "load")
        g.add_conditional_edges("load", lambda s: END if s.get("skipped") else "clean")
        g.add_edge("clean", "chunk")
        g.add_edge("chunk", "enrich")
        g.add_edge("enrich", "dedup")
        g.add_edge("dedup", "index")
        g.add_edge("index", "graph_sync")
        g.add_edge("graph_sync", END)
        return g.compile()

    async def _stage(self, name: str) -> None:
        if self._on_stage is not None:
            await self._on_stage(name)

    async def ingest(
        self,
        source: str,
        domains: list[str],
        user_tags: list[str] | None = None,
        force: bool = False,
        on_stage: StageCallback | None = None,
    ) -> dict[str, Any]:
        self._on_stage = on_stage
        try:
            state = await self.app.ainvoke(
                {"source": source, "domains": domains, "user_tags": user_tags or [], "force": force}
            )
        except Exception as exc:
            log.exception("Ingestion failed for %s", source)
            return {"source": source, "status": DocumentStatus.FAILED, "error": str(exc)}
        finally:
            self._on_stage = None
        doc = state["doc"]
        result = {
            "source": source,
            "doc_id": state["doc_id"],
            "document_name": doc.document_name,
            "status": DocumentStatus.SKIPPED if state.get("skipped") else DocumentStatus.INDEXED,
        }
        if not state.get("skipped"):
            result |= {
                "chunks": len(state.get("chunks", [])),
                "dropped_exact_duplicates": state.get("dropped_exact", 0),
                "dropped_near_duplicates": state.get("dropped_near", 0),
                "converter": doc.converter,
                "fallbacks": state.get("fallbacks", []),
            }
        return result

    async def _load(self, state: IngestState) -> IngestState:
        await self._stage("load")
        doc = await asyncio.to_thread(load_source, state["source"], self.image_dir)
        doc_id = make_doc_id(doc.source_uri)
        doc_hash = document_hash(doc)
        existing = self.registry.get_document(doc_id)
        unchanged = (
            existing is not None
            and existing["content_hash"] == doc_hash
            and existing["status"] == DocumentStatus.INDEXED
            and sorted(existing["domains"]) == sorted(state["domains"])
            and sorted(existing["user_tags"]) == sorted(state["user_tags"])
        )
        return {
            "doc": doc,
            "doc_id": doc_id,
            "doc_hash": doc_hash,
            "skipped": unchanged and not state.get("force", False),
        }

    async def _clean(self, state: IngestState) -> IngestState:
        await self._stage("clean")
        doc = state["doc"]
        return {"doc": doc.model_copy(update={"pages": clean_pages(doc.pages)})}

    async def _chunk(self, state: IngestState) -> IngestState:
        await self._stage("chunk")
        chunks = await asyncio.to_thread(
            self.chunker.chunk, state["doc"], state["doc_id"], state["domains"]
        )
        return {"chunks": chunks}

    async def _enrich(self, state: IngestState) -> IngestState:
        await self._stage("enrich")
        fallbacks = await self.enricher.enrich(state["chunks"], state["user_tags"])
        return {"fallbacks": fallbacks}

    async def _dedup(self, state: IngestState) -> IngestState:
        await self._stage("dedup")
        doc_id = state["doc_id"]
        index = NearDuplicateIndex(self.near_dup_threshold)
        for chunk_id, data in self.registry.minhashes(state["domains"], exclude_doc=doc_id):
            index.add(chunk_id, from_bytes(data))
        seen_hashes: set[str] = set()
        kept: list[Chunk] = []
        signatures: dict[str, bytes] = {}
        dropped_exact = dropped_near = 0
        for chunk in state["chunks"]:
            if chunk.content_hash in seen_hashes or self.registry.find_exact(
                chunk.content_hash, exclude_doc=doc_id
            ):
                dropped_exact += 1
                continue
            body = chunk.embed_text.split("\n\n", 1)[-1]
            mh = minhash(body)
            if len(body.split()) >= 30 and index.find(mh) is not None:
                dropped_near += 1
                continue
            seen_hashes.add(chunk.content_hash)
            index.add(chunk.chunk_id, mh)
            signatures[chunk.chunk_id] = to_bytes(mh)
            kept.append(chunk)
        _relink(kept)
        return {
            "chunks": kept,
            "minhashes": signatures,
            "dropped_exact": dropped_exact,
            "dropped_near": dropped_near,
        }

    async def _index(self, state: IngestState) -> IngestState:
        await self._stage("index")
        doc, doc_id, chunks = state["doc"], state["doc_id"], state["chunks"]
        aliases = self.registry.aliases()
        for chunk in chunks:
            chunk.embedding_model = self.embedding_model

        await self.store.delete_doc(doc_id)
        if chunks:
            dense = await self.embeddings.aembed_documents([c.embed_text for c in chunks])
            sparse_text = await asyncio.to_thread(
                self.sparse.encode_documents, [f"{c.title}\n{c.embed_text}" for c in chunks]
            )
            sparse_tags = await asyncio.to_thread(
                self.sparse.encode_documents, [tags_search_text(c.tags, aliases) for c in chunks]
            )
            await self.store.upsert(chunks, dense, sparse_text, sparse_tags)

        self.registry.replace_chunk_hashes(
            doc_id,
            [
                (c.chunk_id, c.content_hash, c.domains, state["minhashes"].get(c.chunk_id))
                for c in chunks
            ],
        )
        tag_counts: Counter[tuple[str, str]] = Counter(
            (tag, domain) for c in chunks for tag in c.tags for domain in (c.domains or ["_"])
        )
        self.registry.replace_doc_tags(doc_id, tag_counts)
        self.registry.upsert_document(
            doc_id,
            source_uri=doc.source_uri,
            document_name=doc.document_name,
            document_format=doc.document_format,
            title=doc.title,
            content_hash=state["doc_hash"],
            domains=state["domains"],
            user_tags=state["user_tags"],
            status=DocumentStatus.INDEXED,
            chunk_count=len(chunks),
            converter=doc.converter,
            error=None,
        )
        return {}

    async def _graph_sync(self, state: IngestState) -> IngestState:
        if self.graph_sink is None:
            return {}
        await self._stage("graph_sync")
        try:
            await self.graph_sink.sync_document(
                state["doc_id"], state["doc"].document_name, state["chunks"]
            )
        except Exception as exc:
            log.warning("Graph sync failed for %s: %s", state["doc_id"], exc)
            return {"fallbacks": [*state.get("fallbacks", []), "graph_sync_failed"]}
        return {}

    async def delete(self, doc_id: str) -> None:
        await self.store.delete_doc(doc_id)
        self.registry.delete_document(doc_id)
        if self.graph_sink is not None:
            await self.graph_sink.delete_document(doc_id)
