from knowledge_base_mcp_server.ingestion.cleaning import (
    alpha_ratio,
    clean_pages,
    clean_transcript_text,
    is_back_matter,
    is_toc_page,
    merge_overlapping_segments,
    remove_repeated_edge_lines,
    to_embed_body,
)
from knowledge_base_mcp_server.models import Page, TranscriptSegment


def test_running_headers_and_footers_removed():
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    pages = [
        Page(
            number=i,
            markdown=f"Deep Learning Book\n\nBody text about {words[i - 1]}.\n\n"
            f"More on {words[i - 1]} here.\n\nChapter 3 - page {i}",
        )
        for i in range(1, 7)
    ]
    cleaned = remove_repeated_edge_lines(pages)
    for page in cleaned:
        assert "Deep Learning Book" not in page.markdown
        assert "Chapter 3 - page" not in page.markdown
        assert "Body text" in page.markdown


def test_short_documents_keep_repeated_lines():
    pages = [Page(number=i, markdown="Header\n\nBody") for i in range(3)]
    assert remove_repeated_edge_lines(pages) == pages


def test_page_numbers_toc_and_copyright_removed():
    toc = "\n".join(f"Section {i} ........ {i * 3}" for i in range(1, 9))
    pages = [
        Page(number=1, markdown=toc),
        Page(number=2, markdown="Real content.\n\n- 2 -\n\n© 2024 Some Publisher"),
    ]
    assert is_toc_page(toc)
    cleaned = clean_pages(pages)
    assert len(cleaned) == 1
    assert cleaned[0].markdown.strip() == "Real content."


def test_embed_body_strips_markup_but_keeps_code_and_math():
    md = (
        "## Heading\n\nSee [the docs](https://x.io/a) and **bold** text with optimi-\nzation."
        "\n\n![](data:image/png;base64,AAAA)\n\n<!-- comment -->\n\n"
        "```python\nx = a_b * c  # keep **this**\n```\n\n$$\\sum_{i} x_i^2$$"
    )
    body = to_embed_body(md)
    assert "https://" not in body
    assert "the docs" in body
    assert "**bold**" not in body and "bold" in body
    assert "optimization" in body
    assert "base64" not in body and "comment" not in body
    assert "x = a_b * c  # keep **this**" in body
    assert "$$\\sum_{i} x_i^2$$" in body
    assert not body.startswith("#")


def test_transcript_cleanup():
    text = "[Music] so um the the gradient uh points uphill, you know, and we step against it"
    out = clean_transcript_text(text)
    assert "[Music]" not in out
    assert " um " not in f" {out} " and " uh " not in f" {out} "
    assert "the the" not in out
    assert "gradient" in out


def test_overlapping_caption_segments_merged():
    segs = [
        TranscriptSegment(start=0, end=2, text="we compute the gradient"),
        TranscriptSegment(start=2, end=4, text="the gradient of the loss"),
    ]
    merged = merge_overlapping_segments(segs)
    assert merged[1].text == "of the loss"


def test_helpers():
    assert alpha_ratio("12 34 56") == 0.0
    assert alpha_ratio("abc") == 1.0
    assert is_back_matter("References")
    assert is_back_matter("7. Bibliography")
    assert not is_back_matter("Reference architecture")
