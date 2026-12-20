from fakes import FakeLLM

from knowledge_base_mcp_server.ingestion.enrichment import Enricher
from knowledge_base_mcp_server.models import Chunk, ChunkEnrichment, ChunkType


def _chunk(ctype=ChunkType.SECTION, text="Adam combines momentum with RMSProp scaling."):
    return Chunk(
        chunk_id="c1",
        doc_id="d1",
        document_name="n.md",
        document_format="md",
        source_uri="n.md",
        title="Adam",
        section_path=["Adam"],
        heading_level=2,
        ordinal=0,
        type=ctype,
        text=text,
        embed_text=f"Notes > Adam\n\n{text}",
        token_count=10,
        content_hash=f"h-{ctype}",
    )


async def test_llm_enrichment_is_normalized_and_cached(registry):
    llm = FakeLLM(
        structured={
            ChunkEnrichment: lambda p: ChunkEnrichment(
                tags=["Adam", "SGD", "Learning Rates"],
                entities=["Adam", "RMSProp"],
                summary="Adam adapts per-parameter step sizes.",
            )
        }
    )
    enricher = Enricher(llm=llm, cache=registry, aliases={"sgd": "stochastic gradient descent"})
    chunk = _chunk()
    fallbacks = await enricher.enrich([chunk], user_tags=["Optimizers"])
    assert fallbacks == []
    assert chunk.tags == ["optimizer", "adam", "stochastic gradient descent", "learning rate"]
    assert chunk.entities == ["Adam", "RMSProp"]
    assert chunk.summary == "Adam adapts per-parameter step sizes."

    again = _chunk()
    await enricher.enrich([again])
    assert len(llm.calls) == 1
    assert again.summary == chunk.summary


async def test_table_embeds_summary_and_header(registry):
    llm = FakeLLM(
        structured={
            ChunkEnrichment: lambda p: ChunkEnrichment(
                tags=["adam hyperparameters"], entities=[], summary="Default Adam hyperparameters."
            )
        }
    )
    table = _chunk(ChunkType.TABLE, "| param | default |\n|---|---|\n| lr | 1e-3 |")
    await Enricher(llm=llm, cache=registry).enrich([table])
    assert (
        table.embed_text == "Notes > Adam\n\nDefault Adam hyperparameters.\nColumns: param default"
    )
    assert "| lr | 1e-3 |" in table.text


async def test_falls_back_to_yake_when_llm_fails(registry):
    llm = FakeLLM(structured={})
    chunk = _chunk(text="Stochastic gradient descent with momentum accelerates convergence " * 3)
    fallbacks = await Enricher(llm=llm, cache=registry).enrich([chunk])
    assert fallbacks == ["yake_tags"]
    assert chunk.tags
    assert registry.get_enrichment(chunk.content_hash) is None
