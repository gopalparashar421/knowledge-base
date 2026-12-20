import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence

from langchain_core.embeddings import Embeddings

from knowledge_base_mcp_server.ingestion.tags import canonicalize, tags_search_text
from knowledge_base_mcp_server.models import Chunk, SearchHit
from knowledge_base_mcp_server.retrieval.rerank import Reranker
from knowledge_base_mcp_server.storage.qdrant_store import (
    ALL_BRANCHES,
    QdrantStore,
    SparseEncoder,
    build_filter,
)

log = logging.getLogger(__name__)

RRF_K = 60


def rrf_fuse(rankings: Sequence[Sequence[SearchHit]]) -> list[SearchHit]:
    scores: dict[str, float] = {}
    best: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            best.setdefault(cid, hit)
    fused = []
    for cid in sorted(scores, key=scores.get, reverse=True):
        fused.append(best[cid].model_copy(update={"score": scores[cid]}))
    return fused


class HybridRetriever:
    def __init__(
        self,
        store: QdrantStore,
        embeddings: Embeddings,
        sparse: SparseEncoder,
        reranker: Reranker | None = None,
        aliases: Callable[[], Mapping[str, str]] | None = None,
        candidate_k: int = 40,
    ):
        self.store = store
        self.embeddings = embeddings
        self.sparse = sparse
        self.reranker = reranker
        self.aliases = aliases or (lambda: {})
        self.candidate_k = candidate_k

    async def search_one(
        self,
        query: str,
        tags: Sequence[str] = (),
        domains: Sequence[str] | None = None,
        types: Sequence[str] | None = None,
        limit: int = 20,
        branches: Sequence[str] = ALL_BRANCHES,
    ) -> list[SearchHit]:
        aliases = self.aliases()
        tag_terms = canonicalize([*tags, query], aliases, limit=20)
        dense, sparse_text, sparse_tags = await asyncio.gather(
            self.embeddings.aembed_query(query),
            asyncio.to_thread(self.sparse.encode_query, query),
            asyncio.to_thread(self.sparse.encode_query, tags_search_text(tag_terms, aliases)),
        )
        return await self.store.hybrid(
            dense=dense,
            sparse_text=sparse_text,
            sparse_tags=sparse_tags,
            query_filter=build_filter(domains=domains, types=types),
            candidate_k=self.candidate_k,
            limit=limit,
            branches=branches,
        )

    async def search(
        self,
        queries: Sequence[str],
        tags: Sequence[str] = (),
        domains: Sequence[str] | None = None,
        types: Sequence[str] | None = None,
        top_k: int = 8,
        branches: Sequence[str] = ALL_BRANCHES,
        rerank: bool = True,
    ) -> list[SearchHit]:
        queries = [q for q in dict.fromkeys(queries) if q.strip()]
        pool = max(top_k * 3, 20)
        rankings = await asyncio.gather(
            *(self.search_one(q, tags, domains, types, pool, branches) for q in queries)
        )
        fused = rrf_fuse(rankings) if len(rankings) > 1 else list(rankings[0]) if rankings else []
        if rerank and self.reranker is not None and fused:
            try:
                return await self.reranker.rerank(queries[0], fused[:pool], top_k)
            except Exception as exc:
                log.warning("Reranker %s failed: %s", self.reranker.name, exc)
        return fused[:top_k]

    async def neighbours(self, chunk: Chunk, mode: str = "siblings") -> dict[str, Chunk | None]:
        """Small-to-big expansion: the parent section's lead chunk and/or adjacent chunks."""
        wanted = {}
        if mode in ("parent", "all"):
            wanted["parent"] = chunk.parent_id
        if mode in ("siblings", "all"):
            wanted["prev"] = chunk.prev_id
            wanted["next"] = chunk.next_id
        found = {c.chunk_id: c for c in await self.store.get([i for i in wanted.values() if i])}
        return {k: found.get(v) if v else None for k, v in wanted.items()}
