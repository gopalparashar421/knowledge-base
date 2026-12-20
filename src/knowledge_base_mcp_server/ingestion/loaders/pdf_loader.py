import logging
import re
from datetime import UTC, datetime
from pathlib import Path

from knowledge_base_mcp_server.models import LoadedDocument, Page

log = logging.getLogger(__name__)

_HEADING = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)
_MIN_CHARS_PER_PAGE = 200


def _title_from(metadata_title: str, pages: list[Page], fallback: str) -> str:
    if metadata_title.strip():
        return metadata_title.strip()
    for page in pages:
        m = re.search(r"^#{1,2}\s+(.+?)\s*$", page.markdown, re.MULTILINE)
        if m:
            return m.group(1).strip("* ")
    return fallback


def _needs_docling(pages: list[Page]) -> bool:
    """A PDF with almost no extractable text is probably scanned."""
    if not pages:
        return True
    chars = sum(len(p.markdown.strip()) for p in pages)
    return chars / len(pages) < _MIN_CHARS_PER_PAGE


def _load_pymupdf4llm(path: Path, image_dir: Path | None) -> tuple[list[Page], str]:
    import pymupdf4llm

    image_opts = {}
    if image_dir is not None:
        image_dir.mkdir(parents=True, exist_ok=True)
        image_opts = {"write_images": True, "image_path": str(image_dir)}
    chunks = pymupdf4llm.to_markdown(
        str(path), page_chunks=True, header=False, footer=False, show_progress=False, **image_opts
    )
    pages = [
        Page(number=c["metadata"].get("page_number"), markdown=c.get("text", "")) for c in chunks
    ]
    title = chunks[0]["metadata"].get("title", "") if chunks else ""
    return pages, title


def _load_docling(path: Path) -> list[Page]:
    from docling.document_converter import DocumentConverter

    doc = DocumentConverter().convert(str(path)).document
    pages = []
    for page_no in sorted(doc.pages):
        md = doc.export_to_markdown(page_no=page_no)
        if md.strip():
            pages.append(Page(number=page_no, markdown=md))
    return pages


def _load_markitdown(path: Path) -> list[Page]:
    from markitdown import MarkItDown

    return [Page(number=None, markdown=MarkItDown().convert(str(path)).markdown or "")]


def load_pdf(source: str, prefer: str = "auto", image_dir: Path | None = None) -> LoadedDocument:
    """pymupdf4llm first (headings from font sizes, page numbers); Docling for scanned or
    heading-less PDFs when installed; MarkItDown as the last resort."""
    path = Path(source)
    pages: list[Page] = []
    title = ""
    converter = ""

    if prefer in ("auto", "pymupdf4llm"):
        try:
            pages, title = _load_pymupdf4llm(path, image_dir)
            converter = "pymupdf4llm"
        except Exception:
            log.exception("pymupdf4llm failed on %s", path)

    weak = _needs_docling(pages) or not any(_HEADING.search(p.markdown) for p in pages)
    if prefer == "docling" or (prefer == "auto" and weak):
        try:
            docling_pages = _load_docling(path)
            if docling_pages:
                pages, converter = docling_pages, "docling"
        except ImportError:
            log.info("Docling not installed; install the 'docling' extra for scanned PDFs")
        except Exception:
            log.exception("Docling failed on %s", path)

    if not any(p.markdown.strip() for p in pages):
        pages, converter = _load_markitdown(path), "markitdown"

    return LoadedDocument(
        source_uri=str(path),
        document_name=path.name,
        document_format="pdf",
        title=_title_from(title, pages, path.stem),
        pages=pages,
        source_modified_at=datetime.fromtimestamp(path.stat().st_mtime, tz=UTC),
        converter=converter,
    )
