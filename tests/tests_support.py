from knowledge_base_mcp_server.models import Chunk, ChunkType, SearchHit


def chunk(chunk_id: str, **kw) -> Chunk:
    fields = dict(
        chunk_id=chunk_id,
        doc_id="d",
        document_name="doc.md",
        document_format="md",
        source_uri="doc.md",
        title=chunk_id,
        section_path=[chunk_id],
        heading_level=2,
        ordinal=0,
        type=ChunkType.SECTION,
        text=f"text {chunk_id}",
        embed_text=f"doc > {chunk_id}\n\ntext {chunk_id}",
        token_count=2,
        content_hash=chunk_id,
    )
    return Chunk(**(fields | kw))


def hit(chunk_id: str, score: float = 1.0) -> SearchHit:
    return SearchHit(chunk=chunk(chunk_id), score=score)
