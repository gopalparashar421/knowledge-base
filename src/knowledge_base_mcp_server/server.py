import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.lifespan import lifespan
from pydantic import Field

from knowledge_base_mcp_server.config import Settings, get_settings
from knowledge_base_mcp_server.ingestion.loaders import expand_sources
from knowledge_base_mcp_server.models import Chunk, SearchHit
from knowledge_base_mcp_server.services import Services, build_services

log = logging.getLogger(__name__)

INSTRUCTIONS = """Personal knowledge base of ingested documents, web pages and video transcripts.
- Prefer `search` to get verbatim passages with citations and reason over them yourself.
- Use `ask` for a self-contained answer written by the local model, with citations.
- `ingest` accepts a file, a directory or a URL (web page or YouTube) and runs in the background;
  poll `ingestion_status` with the returned job id."""

ServicesFactory = Callable[[Settings], Awaitable[Services]]

ChunkTypeName = Literal[
    "section", "subsection", "table", "image", "code", "transcript", "reference"
]


def hit_view(hit: SearchHit) -> dict[str, Any]:
    return {"score": hit.score, "rerank_score": hit.rerank_score, **chunk_view(hit.chunk)}


def chunk_view(c: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,
        "document_name": c.document_name,
        "section_path": c.section_path,
        "type": c.type,
        "page_start": c.page_start,
        "page_end": c.page_end,
        "time_start_s": c.time_start_s,
        "time_end_s": c.time_end_s,
        "url": c.citation_url,
        "source_uri": c.source_uri,
        "domains": c.domains,
        "tags": c.tags,
        "summary": c.summary,
        "text": c.text,
    }


def outline(chunks: list[Chunk], title: str) -> dict[str, Any]:
    root: dict[str, Any] = {"title": title, "chunks": [], "sections": []}
    for c in chunks:
        node = root
        for part in c.section_path:
            child = next((s for s in node["sections"] if s["title"] == part), None)
            if child is None:
                child = {"title": part, "chunks": [], "sections": []}
                node["sections"].append(child)
            node = child
        node["chunks"].append(
            {
                "chunk_id": c.chunk_id,
                "type": c.type,
                "page_start": c.page_start,
                "time_start_s": c.time_start_s,
                "summary": c.summary,
            }
        )
    return root


def create_server(factory: ServicesFactory = build_services, settings: Settings | None = None):
    @lifespan
    async def app_lifespan(server):
        services = await factory(settings or get_settings())
        try:
            yield {"services": services}
        finally:
            await services.close()

    mcp = FastMCP("knowledge-base", instructions=INSTRUCTIONS, lifespan=app_lifespan)

    def svc(ctx: Context) -> Services:
        return ctx.lifespan_context["services"]

    @mcp.tool
    async def ingest(
        source: Annotated[
            str, Field(description="File path, directory path, or http(s)/YouTube URL")
        ],
        ctx: Context,
        domains: Annotated[
            list[str] | None,
            Field(description="Optional topic labels for this source, e.g. cooking, project-x"),
        ] = None,
        tags: Annotated[list[str] | None, Field(description="Tags added to every chunk")] = None,
        force: Annotated[bool, Field(description="Re-index even if unchanged")] = False,
        pattern: Annotated[str, Field(description="Glob used when source is a directory")] = "**/*",
    ) -> dict[str, Any]:
        """Ingest documents into the knowledge base in the background. Returns a job id."""
        sources = await asyncio.to_thread(expand_sources, source, pattern)
        if not sources:
            raise ToolError(
                f"No supported files found at {source} (supported: pdf, docx, pptx, xlsx, html, "
                "md, txt, web and YouTube URLs)"
            )
        domains = [d.strip().lower() for d in domains or [] if d.strip()]
        job_id = svc(ctx).jobs.submit(source, sources, domains, tags, force)
        return {"job_id": job_id, "sources": len(sources), "preview": sources[:10]}

    @mcp.tool
    async def ingestion_status(job_id: str, ctx: Context) -> dict[str, Any]:
        """Progress and per-document results of an ingestion job."""
        job = svc(ctx).registry.get_job(job_id)
        if job is None:
            raise ToolError(f"Unknown job {job_id}")
        return job

    @mcp.tool
    async def search(
        query: str,
        ctx: Context,
        domains: Annotated[list[str] | None, Field(description="Restrict to these domains")] = None,
        types: Annotated[
            list[ChunkTypeName] | None, Field(description="Restrict chunk types")
        ] = None,
        tags: Annotated[list[str] | None, Field(description="Extra keyphrases to match")] = None,
        top_k: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> dict[str, Any]:
        """Hybrid search (dense + BM25 + tags, reranked). Returns verbatim passages with citation
        data and no generated answer."""
        hits = await svc(ctx).retriever.search(
            [query], tags=tags or [], domains=domains, types=types, top_k=top_k
        )
        return {"query": query, "results": [hit_view(h) for h in hits]}

    @mcp.tool
    async def ask(
        question: str,
        ctx: Context,
        domains: Annotated[list[str] | None, Field(description="Restrict to these domains")] = None,
        top_k: Annotated[int, Field(ge=1, le=20)] = 8,
    ) -> dict[str, Any]:
        """Answer a question with the local retrieval agent. The answer cites sources as [n]."""
        payload = await svc(ctx).agent.ask(question, domains=domains, top_k=top_k)
        return payload.model_dump(mode="json")

    @mcp.tool
    async def get_chunk(
        chunk_id: str,
        ctx: Context,
        expand: Literal["none", "parent", "siblings", "all"] = "none",
    ) -> dict[str, Any]:
        """Fetch one chunk, optionally with its parent section and previous/next chunks."""
        s = svc(ctx)
        found = await s.store.get([chunk_id])
        if not found:
            raise ToolError(f"Unknown chunk {chunk_id}")
        out: dict[str, Any] = {"chunk": chunk_view(found[0])}
        if expand != "none":
            around = await s.retriever.neighbours(found[0], expand)
            out["neighbours"] = {k: chunk_view(v) if v else None for k, v in around.items()}
        return out

    @mcp.tool
    async def get_outline(doc_id: str, ctx: Context) -> dict[str, Any]:
        """Section tree of a document with the chunk ids under each section."""
        s = svc(ctx)
        doc = s.registry.get_document(doc_id)
        if doc is None:
            raise ToolError(f"Unknown document {doc_id}")
        chunks = await s.store.doc_chunks(doc_id)
        return outline(chunks, doc.get("title") or doc["document_name"])

    @mcp.tool
    async def list_documents(ctx: Context, domain: str | None = None) -> list[dict[str, Any]]:
        """Documents in the knowledge base, newest first."""
        return svc(ctx).registry.list_documents(domain)

    @mcp.tool
    async def delete_document(doc_id: str, ctx: Context) -> dict[str, Any]:
        """Remove a document and all its chunks."""
        s = svc(ctx)
        if s.registry.get_document(doc_id) is None:
            raise ToolError(f"Unknown document {doc_id}")
        await s.pipeline.delete(doc_id)
        return {"deleted": doc_id}

    @mcp.tool
    async def reindex(doc_id: str, ctx: Context) -> dict[str, Any]:
        """Re-ingest a document from its original source, even if unchanged."""
        s = svc(ctx)
        doc = s.registry.get_document(doc_id)
        if doc is None:
            raise ToolError(f"Unknown document {doc_id}")
        job_id = s.jobs.submit(
            doc["source_uri"], [doc["source_uri"]], doc["domains"], doc["user_tags"], force=True
        )
        return {"job_id": job_id}

    @mcp.tool
    async def list_tags(
        ctx: Context, domain: str | None = None, limit: Annotated[int, Field(ge=1, le=1000)] = 100
    ) -> list[dict[str, Any]]:
        """Most frequent tags (the controlled vocabulary), optionally per domain."""
        return svc(ctx).registry.list_tags(domain, limit)

    @mcp.tool
    async def add_tag_alias(alias: str, canonical: str, ctx: Context) -> dict[str, str]:
        """Map an abbreviation or synonym to a canonical tag for future ingestion and search."""
        svc(ctx).registry.add_alias(alias, canonical)
        return {"alias": alias.strip().lower(), "canonical": canonical.strip().lower()}

    @mcp.tool
    async def related_concepts(
        term: str, ctx: Context, limit: Annotated[int, Field(ge=1, le=50)] = 10
    ) -> list[dict[str, Any]]:
        """Concepts that co-occur with a term across the knowledge base (needs the concept graph,
        KB_GRAPH_ENABLED=true)."""
        s = svc(ctx)
        if s.graph is None:
            raise ToolError("The concept graph is disabled; set KB_GRAPH_ENABLED=true")
        return await s.graph.related_with_weights(term, limit)

    @mcp.tool
    async def rebuild_graph(ctx: Context) -> dict[str, int]:
        """Rebuild the concept graph from the indexed chunks (no LLM calls)."""
        s = svc(ctx)
        if s.graph is None:
            raise ToolError("The concept graph is disabled; set KB_GRAPH_ENABLED=true")
        return await s.graph.rebuild(s.store)

    return mcp


def run() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    server = create_server(settings=settings)
    if settings.transport == "stdio":
        server.run()
    else:
        server.run(
            transport=settings.transport, host=settings.server_host, port=settings.server_port
        )
