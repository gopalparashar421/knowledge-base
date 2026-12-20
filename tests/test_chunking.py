import numpy as np

from knowledge_base_mcp_server.ingestion.chunking import (
    StructureChunker,
    make_doc_id,
    parse_blocks,
    semantic_split,
)
from knowledge_base_mcp_server.models import (
    Chapter,
    ChunkType,
    LoadedDocument,
    Page,
    TranscriptSegment,
)

FILLER = (
    "Gradient based methods update parameters using first order information about the loss "
    "surface, and their behaviour depends on curvature, noise and the chosen step size. "
)


def _doc(pages: list[Page], title: str = "Optimization Notes") -> LoadedDocument:
    return LoadedDocument(
        source_uri="notes.md",
        document_name="notes.md",
        document_format="md",
        title=title,
        pages=pages,
    )


def _chunk(md: str | list[Page], **kw):
    pages = md if isinstance(md, list) else [Page(markdown=md)]
    chunker = StructureChunker(**({"min_tokens": 40, "max_tokens": 150} | kw))
    return chunker.chunk(_doc(pages), make_doc_id("notes.md"), ["optimization"])


def test_parse_blocks_kinds():
    md = (
        "# Title\n\nPara.\n\n- a\n- b\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\n"
        "```py\nprint(1)\n```\n\n$$a=b$$\n\n![fig](img.png)"
    )
    kinds = [b.kind for b in parse_blocks(md)]
    assert kinds == ["heading", "paragraph", "list", "table", "code", "math", "image"]


def test_sections_have_breadcrumbs_and_no_overlap():
    md = (
        f"# Optimization Notes\n\n## Gradient Descent\n\n{FILLER * 2}\n\n"
        f"## Adam\n\n{FILLER * 2}Adam uses moment estimates.\n"
    )
    chunks = _chunk(md)
    assert [c.section_path for c in chunks] == [
        ["Optimization Notes", "Gradient Descent"],
        ["Optimization Notes", "Adam"],
    ]
    assert chunks[1].embed_text.startswith("Optimization Notes > Adam\n\n")
    assert sum(c.text.count("Adam uses moment estimates.") for c in chunks) == 1
    assert chunks[0].next_id == chunks[1].chunk_id and chunks[1].prev_id == chunks[0].chunk_id


def test_tables_are_atomic_chunks():
    rows = "\n".join(f"| p{i} | {i} |" for i in range(40))
    md = f"# T\n\n## Params\n\n{FILLER}\n\n| name | default |\n|---|---|\n{rows}\n\n{FILLER}"
    chunks = _chunk(md)
    tables = [c for c in chunks if c.type == ChunkType.TABLE]
    assert len(tables) == 1
    assert tables[0].text.count("| p") == 40


def test_small_sections_merge_into_siblings():
    md = f"# T\n\n## A\n\n{FILLER * 2}\n\n### A1\n\nShort note one.\n\n### A2\n\nShort note two."
    chunks = _chunk(md)
    joined = "\n".join(c.text for c in chunks)
    assert "Short note one." in joined and "Short note two." in joined
    assert len(chunks) <= 2


def test_back_matter_is_reference_type():
    md = f"# T\n\n## Body\n\n{FILLER * 2}\n\n## References\n\n1. {FILLER}"
    types = [c.type for c in _chunk(md)]
    assert types[-1] == ChunkType.REFERENCE


def test_oversized_paragraph_is_split_under_max():
    md = f"# T\n\n## Long\n\n{FILLER * 20}"
    chunks = _chunk(md, max_tokens=120)
    assert len(chunks) > 3
    assert all(c.token_count <= 130 for c in chunks)


def test_page_ranges_tracked():
    pages = [
        Page(number=1, markdown=f"# T\n\n## S\n\n{FILLER}"),
        Page(number=2, markdown=f"{FILLER}"),
    ]
    chunks = _chunk(pages, max_tokens=400)
    assert chunks[0].page_start == 1 and chunks[0].page_end == 2


def test_semantic_split_breaks_on_topic_shift():
    sentences = [f"Alpha topic sentence {i}." for i in range(4)] + [
        f"Beta topic sentence {i}." for i in range(4)
    ]

    def embedder(texts):
        return [np.array([1.0, 0.0]) if "Alpha" in t else np.array([0.0, 1.0]) for t in texts]

    parts = semantic_split(" ".join(sentences), max_tokens=500, embedder=embedder, percentile=80)
    assert len(parts) == 2
    assert "Beta" not in parts[0] and "Alpha" not in parts[1]


def test_transcript_windows_follow_chapters_and_times():
    segs = [
        TranscriptSegment(start=t, end=t + 5, text=f"um word{t} the the gradient step {t}")
        for t in range(0, 400, 5)
    ]
    doc = LoadedDocument(
        source_uri="https://www.youtube.com/watch?v=abc",
        document_name="Lecture",
        document_format="youtube",
        title="Lecture",
        segments=segs,
        chapters=[Chapter(start=0, title="Intro"), Chapter(start=200, title="SGD")],
    )
    chunks = StructureChunker(max_tokens=2000).chunk(doc, make_doc_id(doc.source_uri), ["ml"])
    assert {c.type for c in chunks} == {ChunkType.TRANSCRIPT}
    assert {tuple(c.section_path) for c in chunks} == {("Intro",), ("SGD",)}
    for c in chunks:
        assert c.time_end_s - c.time_start_s <= 190
        assert "um" in c.text.split()
        assert " um " not in c.embed_text
    assert chunks[0].citation_url.endswith("&t=0s")


def test_ids_are_deterministic():
    md = f"# T\n\n## S\n\n{FILLER * 2}"
    assert [c.chunk_id for c in _chunk(md)] == [c.chunk_id for c in _chunk(md)]
