import pymupdf
import pytest

from knowledge_base_mcp_server.ingestion.loaders import expand_sources, load_source
from knowledge_base_mcp_server.ingestion.loaders.youtube_loader import (
    parse_chapters,
    video_id_from_url,
)


def _make_pdf(path, pages: int = 2):
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Chapter {i + 1} Convex Optimization", fontsize=22)
        y = 120
        for line in range(12):
            page.insert_text(
                (72, y),
                f"Line {line}: a convex function has a unique global minimum value.",
                fontsize=11,
            )
            y += 16
    doc.save(str(path))


def test_pdf_loader_keeps_pages_and_headings(tmp_path):
    pdf = tmp_path / "convex.pdf"
    _make_pdf(pdf)
    doc = load_source(str(pdf))
    assert doc.document_format == "pdf"
    assert doc.converter == "pymupdf4llm"
    assert [p.number for p in doc.pages] == [1, 2]
    assert doc.pages[0].markdown.lstrip().startswith("#")


def test_markdown_and_pptx_loaders(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("# Notes\n\nSome text.", encoding="utf-8")
    doc = load_source(str(md))
    assert doc.title == "Notes" and doc.document_format == "md"

    from pptx import Presentation

    pres = Presentation()
    for title in ("Backprop", "Adam"):
        slide = pres.slides.add_slide(pres.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = f"{title} body"
    pptx = tmp_path / "deck.pptx"
    pres.save(str(pptx))
    deck = load_source(str(pptx))
    assert [p.number for p in deck.pages] == [1, 2]
    assert "Adam" in deck.pages[1].markdown


def test_expand_sources_filters_supported(tmp_path):
    (tmp_path / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "b.exe").write_text("x", encoding="utf-8")
    assert [p.endswith("a.md") for p in expand_sources(str(tmp_path))] == [True]


def test_unsupported_file_rejected(tmp_path):
    f = tmp_path / "x.exe"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        load_source(str(f))


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
    ],
)
def test_video_id_from_url(url):
    assert video_id_from_url(url) == "dQw4w9WgXcQ"


def test_parse_chapters():
    desc = "Lecture on SGD\n\n0:00 Intro\n02:15 - Momentum\n1:02:03 Adam\nThanks!"
    chapters = parse_chapters(desc)
    assert [(c.start, c.title) for c in chapters] == [
        (0.0, "Intro"),
        (135.0, "Momentum"),
        (3723.0, "Adam"),
    ]
    assert parse_chapters("5:00 Not starting at zero\n6:00 x") == []
