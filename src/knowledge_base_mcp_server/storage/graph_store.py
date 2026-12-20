"""Phase 2 concept graph in Neo4j, built from chunk tags and entities (no extra LLM calls).

(:Document)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(:Concept)
(:Concept)-[:RELATED_TO {weight}]-(:Concept)   weight = number of chunks mentioning both
(:Concept)-[:ALIAS_OF]->(:Concept)
"""

import logging
from collections import defaultdict
from collections.abc import Mapping

from neo4j import AsyncGraphDatabase

from knowledge_base_mcp_server.ingestion.tags import canonicalize
from knowledge_base_mcp_server.models import Chunk
from knowledge_base_mcp_server.storage.lancedb_store import LanceDBStore

log = logging.getLogger(__name__)

_CONSTRAINTS = [
    "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
]

_UPSERT = """
MERGE (d:Document {doc_id: $doc_id})
SET d.name = $document_name
WITH d
UNWIND $chunks AS ch
MERGE (c:Chunk {chunk_id: ch.chunk_id})
SET c.title = ch.title, c.doc_id = $doc_id
MERGE (d)-[:HAS_CHUNK]->(c)
WITH c, ch
UNWIND ch.concepts AS name
MERGE (k:Concept {name: name})
MERGE (c)-[:MENTIONS]->(k)
"""

_DOC_CONCEPTS = """
MATCH (:Document {doc_id: $doc_id})-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(k:Concept)
RETURN DISTINCT k.name AS name
"""

_DELETE_DOC = """
MATCH (d:Document {doc_id: $doc_id})
OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
DETACH DELETE c, d
"""

_CLEAR_RELATIONS = """
UNWIND $names AS name
MATCH (:Concept {name: name})-[r:RELATED_TO]-(:Concept)
DELETE r
"""

_BUILD_RELATIONS = """
UNWIND $names AS name
MATCH (a:Concept {name: name})<-[:MENTIONS]-(ch:Chunk)-[:MENTIONS]->(b:Concept)
WHERE a <> b
WITH a, b, count(DISTINCT ch) AS weight
MERGE (a)-[r:RELATED_TO]-(b)
SET r.weight = weight
"""

_DROP_UNMENTIONED = """
MATCH (k:Concept)
WHERE NOT (k)<-[:MENTIONS]-() AND NOT (k)-[:ALIAS_OF]->()
DETACH DELETE k
"""

_DROP_ORPHANS = """
MATCH (k:Concept) WHERE NOT (k)--() DELETE k
"""

_ALIASES = """
UNWIND $pairs AS pair
MATCH (canonical:Concept {name: pair[1]})
MERGE (alias:Concept {name: pair[0]})
MERGE (alias)-[:ALIAS_OF]->(canonical)
"""

_RELATED = """
MATCH (seed:Concept) WHERE seed.name IN $names
OPTIONAL MATCH (seed)-[:ALIAS_OF]-(al:Concept)
WITH collect(DISTINCT seed) + collect(DISTINCT al) AS seeds
UNWIND seeds AS s
MATCH (s)-[r:RELATED_TO]-(other:Concept)
WHERE NOT other.name IN $names AND NOT other IN seeds
RETURN other.name AS name, sum(r.weight) AS weight
ORDER BY weight DESC
LIMIT $limit
"""


async def _exec(session, query: str, **params) -> None:
    result = await session.run(query, **params)
    await result.consume()


def chunk_concepts(chunk: Chunk, aliases: Mapping[str, str] | None = None) -> list[str]:
    return canonicalize([*chunk.tags, *chunk.entities], aliases, limit=30)


class Neo4jGraphStore:
    def __init__(self, uri: str, user: str, password: str, aliases=None):
        self.driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
        self.aliases = aliases or (lambda: None)

    async def init(self) -> None:
        async with self.driver.session() as s:
            for stmt in _CONSTRAINTS:
                await _exec(s, stmt)

    async def close(self) -> None:
        await self.driver.close()

    async def sync_document(self, doc_id: str, document_name: str, chunks: list[Chunk]) -> None:
        aliases = self.aliases()
        previous = await self._doc_concepts(doc_id)
        payload = [
            {"chunk_id": c.chunk_id, "title": c.title, "concepts": chunk_concepts(c, aliases)}
            for c in chunks
        ]
        current = {n for p in payload for n in p["concepts"]}
        async with self.driver.session() as s:
            await _exec(s, _DELETE_DOC, doc_id=doc_id)
            if payload:
                await _exec(s, _UPSERT, doc_id=doc_id, document_name=document_name, chunks=payload)
            await self._refresh(s, previous | current)
            if aliases:
                await _exec(s, _ALIASES, pairs=[[a, c] for a, c in aliases.items()])
            await self._drop_orphans(s)

    async def delete_document(self, doc_id: str) -> None:
        previous = await self._doc_concepts(doc_id)
        async with self.driver.session() as s:
            await _exec(s, _DELETE_DOC, doc_id=doc_id)
            await self._refresh(s, previous)
            await self._drop_orphans(s)

    @staticmethod
    async def _refresh(session, names: set[str]) -> None:
        await _exec(session, _CLEAR_RELATIONS, names=sorted(names))
        await _exec(session, _BUILD_RELATIONS, names=sorted(names))

    @staticmethod
    async def _drop_orphans(session) -> None:
        await _exec(session, _DROP_UNMENTIONED)
        await _exec(session, _DROP_ORPHANS)

    async def _doc_concepts(self, doc_id: str) -> set[str]:
        async with self.driver.session() as s:
            result = await s.run(_DOC_CONCEPTS, doc_id=doc_id)
            return {r["name"] async for r in result}

    async def related_concepts(self, terms: list[str], limit: int = 10) -> list[str]:
        names = canonicalize(terms, self.aliases(), limit=20)
        if not names:
            return []
        async with self.driver.session() as s:
            result = await s.run(_RELATED, names=names, limit=limit)
            return [r["name"] async for r in result]

    async def related_with_weights(self, term: str, limit: int = 10) -> list[dict]:
        names = canonicalize([term], self.aliases())
        async with self.driver.session() as s:
            result = await s.run(_RELATED, names=names, limit=limit)
            return [{"concept": r["name"], "weight": r["weight"]} async for r in result]

    async def rebuild(self, store: LanceDBStore) -> dict[str, int]:
        """Recreate the whole graph from indexed chunks."""
        by_doc: dict[str, list[Chunk]] = defaultdict(list)
        names: dict[str, str] = {}
        async for chunk in store.scroll():
            by_doc[chunk.doc_id].append(chunk)
            names[chunk.doc_id] = chunk.document_name
        async with self.driver.session() as s:
            await _exec(s, "MATCH (n) WHERE n:Document OR n:Chunk OR n:Concept DETACH DELETE n")
        for doc_id, chunks in by_doc.items():
            await self.sync_document(doc_id, names[doc_id], sorted(chunks, key=lambda c: c.ordinal))
        return {"documents": len(by_doc), "chunks": sum(len(v) for v in by_doc.values())}
