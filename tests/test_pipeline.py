from knowledge_base_mcp_server.models import DocumentStatus
from knowledge_base_mcp_server.storage.qdrant_store import BM25_TAGS, BM25_TEXT, build_filter

PARA = (
    "The Delta Exchange REST API authenticates requests with an api-key header and an HMAC "
    "SHA256 signature built from the method, timestamp, path, query string and body. "
)


def _write_docs(tmp_path):
    a = tmp_path / "delta.md"
    a.write_text(
        f"# Delta Exchange API\n\n## Authentication\n\n{PARA * 3}\n\n"
        "## Place Order\n\nThe place order endpoint accepts product_id, size, side, limit_price "
        "and order_type. Bracket orders attach stop loss and take profit legs to an entry. "
        "Post only orders are rejected if they would match immediately against resting liquidity.",
        encoding="utf-8",
    )
    b = tmp_path / "copy.md"
    b.write_text(f"# Copy\n\n## Auth copy\n\n{PARA * 3}", encoding="utf-8")
    return a, b


async def test_ingest_search_idempotent_delete(tmp_path, pipeline, store, sparse, registry):
    a, b = _write_docs(tmp_path)

    first = await pipeline.ingest(str(a), ["delta-exchange-api"], ["trading"])
    assert first["status"] == DocumentStatus.INDEXED, first
    assert first["chunks"] >= 2
    assert await store.count() == first["chunks"]

    again = await pipeline.ingest(str(a), ["delta-exchange-api"], ["trading"])
    assert again["status"] == DocumentStatus.SKIPPED

    dup = await pipeline.ingest(str(b), ["delta-exchange-api"])
    assert dup["dropped_exact_duplicates"] == 1
    assert dup["chunks"] == 0

    hits = await store.hybrid(
        dense=None,
        sparse_text=sparse.encode_query("bracket order stop loss"),
        sparse_tags=None,
        query_filter=build_filter(domains=["delta-exchange-api"]),
        branches=(BM25_TEXT, BM25_TAGS),
    )
    assert hits and hits[0].chunk.title == "Place Order"
    assert "trading" in hits[0].chunk.tags

    docs = registry.list_documents("delta-exchange-api")
    assert {d["document_name"] for d in docs} == {"delta.md", "copy.md"}
    assert any(t["tag"] == "trading" for t in registry.list_tags("delta-exchange-api"))

    await pipeline.delete(first["doc_id"])
    assert await store.count() == 0
    assert registry.get_document(first["doc_id"]) is None


async def test_failed_source_reports_error(pipeline):
    result = await pipeline.ingest("does/not/exist.pdf", ["ml"])
    assert result["status"] == DocumentStatus.FAILED
    assert "exist.pdf" in result["error"]
