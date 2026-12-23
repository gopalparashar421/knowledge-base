from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator, Sequence
from datetime import timedelta
from pathlib import Path

import lancedb
import pyarrow as pa
from filelock import AsyncFileLock
from lancedb.index import FTS

from knowledge_base_mcp_server.models import Chunk, ChunkType, SearchHit

DENSE = "dense"
BM25_TEXT = "bm25_text"
BM25_TAGS = "bm25_tags"
ALL_BRANCHES = (DENSE, BM25_TEXT, BM25_TAGS)

_FTS_COLUMNS = ("fts_text", "fts_tags")
_RRF_K = 60


def build_filter(
    domains: Sequence[str] | None = None,
    types: Sequence[str] | None = None,
    doc_ids: Sequence[str] | None = None,
    include_references: bool = False,
) -> str | None:
    clauses = []

    def sql_string(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    if domains:
        values = ", ".join(sql_string(value) for value in domains)
        clauses.append(f"array_has_any(domains, [{values}])")
    if types:
        values = ", ".join(sql_string(value) for value in types)
        clauses.append(f"type IN ({values})")
    elif not include_references:
        clauses.append(f"type != {sql_string(ChunkType.REFERENCE.value)}")
    if doc_ids:
        values = ", ".join(sql_string(value) for value in doc_ids)
        clauses.append(f"doc_id IN ({values})")
    return " AND ".join(clauses) if clauses else None


class LanceDBStore:
    def __init__(self, db, table_name: str, dim: int, path: Path):
        self.db = db
        self.table_name = table_name
        self.dim = dim
        self.path = path
        self._write_lock = AsyncFileLock(str(path / ".write.lock"), timeout=120)

    @classmethod
    async def open(cls, path: Path, table_name: str, dim: int) -> LanceDBStore:
        path.mkdir(parents=True, exist_ok=True)
        db = await lancedb.connect_async(str(path), read_consistency_interval=timedelta(0))
        store = cls(db, table_name, dim, path)
        try:
            async with store._write_lock:
                page_token = None
                exists = False
                while True:
                    listing = await db.list_tables(page_token=page_token)
                    if table_name in listing.tables:
                        exists = True
                        break
                    if listing.page_token is None:
                        break
                    page_token = listing.page_token
                if not exists:
                    await db.create_table(table_name, schema=store._schema(dim))
                table = await db.open_table(table_name)
                schema = await table.schema()
                vector_type = schema.field("vector").type
                if not pa.types.is_fixed_size_list(vector_type) or vector_type.list_size != dim:
                    raise RuntimeError(
                        f"LanceDB table {table_name!r} has vector size "
                        f"{getattr(vector_type, 'list_size', None)}, but the embedding model "
                        f"produces {dim}. Re-index into a new table."
                    )
                if await table.count_rows():
                    await store._ensure_fts_indexes(table)
        except Exception:
            db.close()
            raise
        return store

    @staticmethod
    def _schema(dim: int) -> pa.Schema:
        return pa.schema(
            [
                pa.field("chunk_id", pa.string(), nullable=False),
                pa.field("doc_id", pa.string(), nullable=False),
                pa.field("domains", pa.list_(pa.string()), nullable=False),
                pa.field("type", pa.string(), nullable=False),
                pa.field("document_format", pa.string(), nullable=False),
                pa.field("payload", pa.string(), nullable=False),
                pa.field("fts_text", pa.string(), nullable=False),
                pa.field("fts_tags", pa.string(), nullable=False),
                pa.field("vector", pa.list_(pa.float32(), dim), nullable=False),
            ]
        )

    async def close(self) -> None:
        self.db.close()

    async def _table(self):
        return await self.db.open_table(self.table_name)

    async def _ensure_fts_indexes(self, table) -> None:
        indices = await table.list_indices()
        names = {index.name for index in indices}
        for column in _FTS_COLUMNS:
            name = f"{column}_idx"
            if name not in names:
                await table.create_index(column, config=FTS(), name=name)

    @staticmethod
    def _rows(
        chunks: Sequence[Chunk],
        dense: Sequence[Sequence[float]],
        tags_text: Sequence[str],
    ) -> list[dict]:
        rows = []
        for chunk, vector, tags in zip(chunks, dense, tags_text, strict=True):
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "domains": chunk.domains,
                    "type": chunk.type.value,
                    "document_format": chunk.document_format,
                    "payload": chunk.model_dump_json(),
                    "fts_text": f"{chunk.title}\n{chunk.embed_text}",
                    "fts_tags": tags,
                    "vector": list(vector),
                }
            )
        return rows

    async def upsert(
        self,
        chunks: Sequence[Chunk],
        dense: Sequence[Sequence[float]],
        tags_text: Sequence[str] | None = None,
    ) -> None:
        if not chunks:
            return
        tag_texts = (
            tags_text if tags_text is not None else [", ".join(chunk.tags) for chunk in chunks]
        )
        rows = self._rows(chunks, dense, tag_texts)
        async with self._write_lock:
            table = await self._table()
            (
                await table.merge_insert("chunk_id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(rows)
            )
            await self._ensure_fts_indexes(table)

    async def replace_doc(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        dense: Sequence[Sequence[float]],
        tags_text: Sequence[str],
    ) -> None:
        rows = self._rows(chunks, dense, tags_text)
        async with self._write_lock:
            table = await self._table()
            existing = await (
                table.query()
                .where(build_filter(doc_ids=[doc_id], include_references=True))
                .select(["chunk_id"])
                .to_list()
            )
            existing_ids = {row["chunk_id"] for row in existing}
            new_ids = {row["chunk_id"] for row in rows}

            if rows:
                (
                    await table.merge_insert("chunk_id")
                    .when_matched_update_all()
                    .when_not_matched_insert_all()
                    .execute(rows)
                )
                stale_ids = sorted(existing_ids - new_ids)
                for start in range(0, len(stale_ids), 500):
                    ids = ", ".join(
                        "'" + chunk_id.replace("'", "''") + "'"
                        for chunk_id in stale_ids[start : start + 500]
                    )
                    await table.delete(f"chunk_id IN ({ids})")
                await self._ensure_fts_indexes(table)
            elif existing_ids:
                await table.delete(build_filter(doc_ids=[doc_id], include_references=True))

    async def delete_doc(self, doc_id: str) -> None:
        async with self._write_lock:
            table = await self._table()
            await table.delete(build_filter(doc_ids=[doc_id], include_references=True))

    async def _branch_search(
        self,
        table,
        branch: str,
        query: Sequence[float] | str,
        query_filter: str | None,
        candidate_k: int,
    ) -> list[SearchHit]:
        if branch == DENSE:
            search = (await table.search(list(query))).distance_type("cosine")
            score_column = "_distance"
        else:
            column = "fts_text" if branch == BM25_TEXT else "fts_tags"
            search = await table.search(str(query), query_type="fts", fts_columns=column)
            score_column = "_score"
        if query_filter:
            search = search.where(query_filter)
        rows = await search.select(["payload", score_column]).limit(candidate_k).to_list()
        hits = []
        for row in rows:
            value = float(row[score_column])
            score = 1.0 - value if branch == DENSE else value
            hits.append(SearchHit(chunk=Chunk.model_validate_json(row["payload"]), score=score))
        return hits

    async def hybrid(
        self,
        dense: Sequence[float] | None,
        text_query: str | None,
        tags_query: str | None,
        query_filter: str | None = None,
        candidate_k: int = 40,
        limit: int = 20,
        branches: Sequence[str] = ALL_BRANCHES,
    ) -> list[SearchHit]:
        table = await self._table()
        if not await table.count_rows():
            return []

        searches = []
        if DENSE in branches and dense is not None:
            searches.append(self._branch_search(table, DENSE, dense, query_filter, candidate_k))
        if BM25_TEXT in branches and text_query:
            searches.append(
                self._branch_search(table, BM25_TEXT, text_query, query_filter, candidate_k)
            )
        if BM25_TAGS in branches and tags_query:
            searches.append(
                self._branch_search(table, BM25_TAGS, tags_query, query_filter, candidate_k)
            )
        if not searches:
            return []

        rankings = await asyncio.gather(*searches)
        scores: dict[str, float] = defaultdict(float)
        hits_by_id: dict[str, SearchHit] = {}
        for ranking in rankings:
            for rank, hit in enumerate(ranking):
                chunk_id = hit.chunk.chunk_id
                scores[chunk_id] += 1.0 / (_RRF_K + rank + 1)
                hits_by_id.setdefault(chunk_id, hit)
        ordered_ids = sorted(scores, key=scores.get, reverse=True)[:limit]
        return [
            hits_by_id[chunk_id].model_copy(update={"score": scores[chunk_id]})
            for chunk_id in ordered_ids
        ]

    async def get(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        ids = list(dict.fromkeys(chunk_id for chunk_id in chunk_ids if chunk_id))
        if not ids:
            return []
        values = ", ".join("'" + chunk_id.replace("'", "''") + "'" for chunk_id in ids)
        table = await self._table()
        rows = await (
            table.query().where(f"chunk_id IN ({values})").select(["chunk_id", "payload"]).to_list()
        )
        by_id = {row["chunk_id"]: Chunk.model_validate_json(row["payload"]) for row in rows}
        return [by_id[chunk_id] for chunk_id in ids if chunk_id in by_id]

    async def scroll(
        self, query_filter: str | None = None, batch: int = 256
    ) -> AsyncIterator[Chunk]:
        table = await self._table()
        offset = 0
        while True:
            query = table.query()
            if query_filter:
                query = query.where(query_filter)
            rows = await query.select(["payload"]).limit(batch).offset(offset).to_list()
            for row in rows:
                yield Chunk.model_validate_json(row["payload"])
            if len(rows) < batch:
                break
            offset += batch

    async def doc_chunks(self, doc_id: str) -> list[Chunk]:
        chunks = [
            chunk
            async for chunk in self.scroll(build_filter(doc_ids=[doc_id], include_references=True))
        ]
        return sorted(chunks, key=lambda chunk: chunk.ordinal)

    async def count(self) -> int:
        table = await self._table()
        return await table.count_rows()
