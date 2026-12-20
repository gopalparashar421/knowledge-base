from pathlib import Path

from knowledge_base_mcp_server.ingestion.loaders.markitdown_loader import (
    SUPPORTED_SUFFIXES,
    load_with_markitdown,
)
from knowledge_base_mcp_server.ingestion.loaders.pdf_loader import load_pdf
from knowledge_base_mcp_server.ingestion.loaders.youtube_loader import is_youtube_url, load_youtube
from knowledge_base_mcp_server.models import LoadedDocument

SUPPORTED_FILE_SUFFIXES = SUPPORTED_SUFFIXES | {".pdf"}


def load_source(source: str, image_dir: Path | None = None) -> LoadedDocument:
    if is_youtube_url(source):
        return load_youtube(source)
    if source.startswith(("http://", "https://")):
        return load_with_markitdown(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(source)
    if path.suffix.lower() == ".pdf":
        return load_pdf(str(path.resolve()), image_dir=image_dir)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return load_with_markitdown(str(path.resolve()))


def expand_sources(source: str, pattern: str = "**/*") -> list[str]:
    """A directory expands to every supported file beneath it; a URL or supported file is one
    source; anything else yields nothing."""
    if source.startswith(("http://", "https://")):
        return [source]
    path = Path(source)
    if path.is_dir():
        return sorted(
            str(p.resolve())
            for p in path.glob(pattern)
            if p.is_file() and p.suffix.lower() in SUPPORTED_FILE_SUFFIXES
        )
    if path.is_file() and path.suffix.lower() in SUPPORTED_FILE_SUFFIXES:
        return [str(path.resolve())]
    return []


__all__ = ["SUPPORTED_FILE_SUFFIXES", "expand_sources", "load_source"]
