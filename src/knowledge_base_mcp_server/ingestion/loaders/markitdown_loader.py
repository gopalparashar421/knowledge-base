import re
from datetime import UTC, datetime
from pathlib import Path

from knowledge_base_mcp_server.models import DocumentFormat, LoadedDocument, Page

_SLIDE_MARKER = re.compile(r"^<!-- Slide number: (\d+) -->\s*$", re.MULTILINE)
_FIRST_HEADING = re.compile(r"^#{1,3}\s+(.+?)\s*#*\s*$", re.MULTILINE)

_FORMATS: dict[str, DocumentFormat] = {
    ".docx": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
    ".html": "html",
    ".htm": "html",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
}

SUPPORTED_SUFFIXES = frozenset(_FORMATS)


def _split_slides(markdown: str) -> list[Page]:
    markers = list(_SLIDE_MARKER.finditer(markdown))
    if not markers:
        return [Page(number=None, markdown=markdown)]
    pages = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(markdown)
        body = markdown[m.end() : end].strip()
        if body:
            pages.append(Page(number=int(m.group(1)), markdown=body))
    return pages


def load_with_markitdown(source: str) -> LoadedDocument:
    from markitdown import MarkItDown

    is_url = source.startswith(("http://", "https://"))
    suffix = "" if is_url else Path(source).suffix.lower()
    fmt: DocumentFormat = "html" if is_url else _FORMATS.get(suffix, "txt")

    result = MarkItDown(enable_plugins=False).convert(source)
    markdown = result.markdown or ""
    pages = _split_slides(markdown) if fmt == "pptx" else [Page(number=None, markdown=markdown)]

    name = source if is_url else Path(source).name
    title = result.title or ""
    if not title:
        m = _FIRST_HEADING.search(markdown)
        title = m.group(1).strip() if m else (name if is_url else Path(source).stem)

    modified = None
    if not is_url:
        modified = datetime.fromtimestamp(Path(source).stat().st_mtime, tz=UTC)

    return LoadedDocument(
        source_uri=source,
        document_name=name,
        document_format=fmt,
        title=title,
        pages=pages,
        source_modified_at=modified,
        converter="markitdown",
    )
