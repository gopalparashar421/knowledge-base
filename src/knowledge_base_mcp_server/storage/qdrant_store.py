import logging
from collections.abc import AsyncIterator, Sequence

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from knowledge_base_mcp_server.models import Chunk, ChunkType, SearchHit

log = logging.getLogger(__name__)

DENSE = "dense"
BM25_TEXT = "bm25_text"
BM25_TAGS = "bm25_tags"
ALL_BRANCHES = (DENSE, BM25_TEXT, BM25_TAGS)

_KEYWORD_INDEXES = ("doc_id", "domains", "tags", "type", "document_format")


class SparseEncoder:
    """BM25 term weights from fastembed; IDF is applied server-side by Qdrant."""

    def __init__(self, model_name: str = "Qdrant/bm25"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    @staticmethod
    def _to_qdrant(emb) -> qm.SparseVector:
        return qm.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())

    def encode_documents(self, texts: Sequence[str]) -> list[qm.SparseVector]:
        return [self._to_qdrant(e) for e in self.model.embed(list(texts))]

    def encode_query(self, text: str) -> qm.SparseVector:
        return self._to_qdrant(next(iter(self.model.query_embed(text))))


def build_filter(
    domains: Sequence[str] | None = None,
    types: Sequence[str] | None = None,
    doc_ids: Sequence[str] | None = None,
    include_references: bool = False,
) -> qm.Filter | None:
    must: list[qm.Condition] = []
    must_not: list[qm.Condition] = []
    if domains:
        must.append(qm.FieldCondition(key="domains", match=qm.MatchAny(any=list(domains))))
    if types:
        must.append(qm.FieldCondition(key="type", match=qm.MatchAny(any=list(types))))
    elif not include_references:
        must_not.append(
            qm.FieldCondition(key="type", match=qm.MatchValue(value=ChunkType.REFERENCE.value))
        )
    if doc_ids:
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids))))
    if not must and not must_not:
        return None
    return qm.Filter(must=must or None, must_not=must_not or None)


class QdrantStore:
    def __init__(self, client: AsyncQdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim

    async def ensure_collection(self) -> None:
        if await self.client.collection_exists(self.collection):
            info = await self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            size = vectors[DENSE].size if isinstance(vectors, dict) else None
            if size != self.dim:
                raise RuntimeError(
                    f"Collection {self.collection!r} has dense size {size}, but the embedding "
                    f"model produces {self.dim}. Re-index into a new collection."
                )
            return
        await self.client.create_collection(
            self.collection,
            vectors_config={DENSE: qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={
                BM25_TEXT: qm.SparseVectorParams(modifier=qm.Modifier.IDF),
                BM25_TAGS: qm.SparseVectorParams(modifier=qm.Modifier.IDF),
            },
        )
        for field in _KEYWORD_INDEXES:
            await self.client.create_payload_index(
                self.collection, field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD
            )

    async def upsert(
        self,
        chunks: Sequence[Chunk],
        dense: Sequence[Sequence[float]],
        sparse_text: Sequence[qm.SparseVector],
        sparse_tags: Sequence[qm.SparseVector],
        batch_size: int = 64,
    ) -> None:
        points = [
            qm.PointStruct(
                id=c.chunk_id,
                vector={DENSE: list(d), BM25_TEXT: st, BM25_TAGS: sg},
                payload=c.model_dump(mode="json"),
            )
            for c, d, st, sg in zip(chunks, dense, sparse_text, sparse_tags, strict=True)
        ]
        for i in range(0, len(points), batch_size):
            await self.client.upsert(self.collection, points=points[i : i + batch_size], wait=True)

    async def delete_doc(self, doc_id: str) -> None:
        await self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))]
                )
            ),
            wait=True,
        )

    async def hybrid(
        self,
        dense: Sequence[float] | None,
        sparse_text: qm.SparseVector | None,
        sparse_tags: qm.SparseVector | None,
        query_filter: qm.Filter | None = None,
        candidate_k: int = 40,
        limit: int = 20,
        branches: Sequence[str] = ALL_BRANCHES,
    ) -> list[SearchHit]:
        prefetch = []
        if DENSE in branches and dense is not None:
            prefetch.append(qm.Prefetch(query=list(dense), using=DENSE, limit=candidate_k))
        if BM25_TEXT in branches and sparse_text is not None and sparse_text.indices:
            prefetch.append(qm.Prefetch(query=sparse_text, using=BM25_TEXT, limit=candidate_k))
        if BM25_TAGS in branches and sparse_tags is not None and sparse_tags.indices:
            prefetch.append(qm.Prefetch(query=sparse_tags, using=BM25_TAGS, limit=candidate_k))
        if not prefetch:
            return []
        if len(prefetch) == 1:
            p = prefetch[0]
            resp = await self.client.query_points(
                self.collection,
                query=p.query,
                using=p.using,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        else:
            resp = await self.client.query_points(
                self.collection,
                prefetch=[p.model_copy(update={"filter": query_filter}) for p in prefetch],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        return [
            SearchHit(chunk=Chunk.model_validate(p.payload), score=p.score) for p in resp.points
        ]

    async def get(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        ids = [cid for cid in dict.fromkeys(chunk_ids) if cid]
        if not ids:
            return []
        records = await self.client.retrieve(self.collection, ids=ids, with_payload=True)
        by_id = {str(r.id): Chunk.model_validate(r.payload) for r in records}
        return [by_id[i] for i in ids if i in by_id]

    async def scroll(
        self, query_filter: qm.Filter | None = None, batch: int = 256
    ) -> AsyncIterator[Chunk]:
        offset = None
        while True:
            records, offset = await self.client.scroll(
                self.collection,
                scroll_filter=query_filter,
                limit=batch,
                offset=offset,
                with_payload=True,
            )
            for r in records:
                yield Chunk.model_validate(r.payload)
            if offset is None:
                break

    async def doc_chunks(self, doc_id: str) -> list[Chunk]:
        flt = build_filter(doc_ids=[doc_id], include_references=True)
        chunks = [c async for c in self.scroll(flt)]
        return sorted(chunks, key=lambda c: c.ordinal)

    async def count(self) -> int:
        return (await self.client.count(self.collection, exact=True)).count
