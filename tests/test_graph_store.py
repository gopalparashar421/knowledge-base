"""Neo4j concept graph integration tests.

The fixture wipes Document/Chunk/Concept nodes, so the tests only run against a throwaway
instance named explicitly in KB_TEST_NEO4J_URI (e.g. bolt://localhost:7687).
"""

import os

import pytest
from tests_support import chunk

pytest.importorskip("neo4j")

from knowledge_base_mcp_server.storage.graph_store import Neo4jGraphStore, chunk_concepts  # noqa: E402

URI = os.environ.get("KB_TEST_NEO4J_URI")
pytestmark = pytest.mark.skipif(not URI, reason="set KB_TEST_NEO4J_URI to a throwaway Neo4j")

ALIASES = {"sl": "stop loss"}


@pytest.fixture
async def graph():
    store = Neo4jGraphStore(
        URI,
        os.environ.get("KB_TEST_NEO4J_USER", "neo4j"),
        os.environ.get("KB_TEST_NEO4J_PASSWORD", "knowledge-base"),
        aliases=lambda: ALIASES,
    )
    await store.init()
    async with store.driver.session() as s:
        wipe = "MATCH (n) WHERE n:Document OR n:Chunk OR n:Concept DETACH DELETE n"
        await (await s.run(wipe)).consume()
    yield store
    await store.close()


def _c(chunk_id, doc_id, tags, entities=(), ordinal=0):
    return chunk(chunk_id, doc_id=doc_id, tags=list(tags), entities=list(entities), ordinal=ordinal)


DOC_A = [
    _c("a1", "A", ["bracket order", "stop loss"]),
    _c("a2", "A", ["stop loss"], ["take profit"], ordinal=1),
]
DOC_B = [
    _c("b1", "B", ["stop loss", "take profit"]),
    _c("b2", "B", ["position sizing", "stop loss"], ordinal=1),
]


async def _weights(graph, term):
    return {r["concept"]: r["weight"] for r in await graph.related_with_weights(term)}


async def _concept_names(graph):
    async with graph.driver.session() as s:
        result = await s.run("MATCH (k:Concept) RETURN k.name AS name")
        return {r["name"] async for r in result}


async def test_co_occurrence_weights_across_documents(graph):
    await graph.sync_document("A", "a.md", DOC_A)
    await graph.sync_document("B", "b.md", DOC_B)
    assert await _weights(graph, "stop loss") == {
        "take profit": 2,
        "bracket order": 1,
        "position sizing": 1,
    }
    assert await graph.related_concepts(["bracket order"]) == ["stop loss"]
    assert set(await graph.related_concepts(["stop loss", "take profit"])) == {
        "bracket order",
        "position sizing",
    }


async def test_alias_resolves_to_canonical(graph):
    await graph.sync_document("A", "a.md", DOC_A)
    assert set(await graph.related_concepts(["sl"])) == {"bracket order", "take profit"}
    assert "sl" in await _concept_names(graph)


async def test_resync_replaces_old_relations(graph):
    await graph.sync_document("A", "a.md", DOC_A)
    await graph.sync_document("A", "a.md", [_c("a1", "A", ["bracket order", "take profit"])])
    assert await _weights(graph, "bracket order") == {"take profit": 1}
    assert await _weights(graph, "stop loss") == {}
    assert "stop loss" not in await _concept_names(graph)


async def test_delete_document_drops_its_concepts(graph):
    await graph.sync_document("A", "a.md", DOC_A)
    await graph.sync_document("B", "b.md", DOC_B)
    await graph.delete_document("B")
    assert await _weights(graph, "stop loss") == {"take profit": 1, "bracket order": 1}
    names = await _concept_names(graph)
    assert "position sizing" not in names
    await graph.delete_document("A")
    assert await _concept_names(graph) == set()


async def test_rebuild_from_store(graph):
    class Store:
        async def scroll(self):
            for c in [*DOC_A, *DOC_B]:
                yield c

    assert await graph.rebuild(Store()) == {"documents": 2, "chunks": 4}
    assert (await _weights(graph, "stop loss"))["take profit"] == 2


async def test_pipeline_syncs_and_deletes(graph, pipeline, tmp_path):
    pipeline.graph_sink = graph
    md = tmp_path / "orders.md"
    md.write_text(
        "# Orders\n\n## Bracket Orders\n\n"
        + "Bracket orders attach stop loss and take profit legs to the entry order. " * 6,
        encoding="utf-8",
    )
    result = await pipeline.ingest(str(md), ["delta-exchange-api"], user_tags=["bracket order"])
    assert "graph_sync_failed" not in result.get("fallbacks", [])
    assert await graph.related_concepts(["bracket order"])
    await pipeline.delete(result["doc_id"])
    assert await _concept_names(graph) == set()


def test_chunk_concepts_merges_tags_and_entities():
    c = _c("x", "X", ["SL", "Bracket Orders"], ["stop loss"])
    assert chunk_concepts(c, ALIASES) == ["stop loss", "bracket order"]
