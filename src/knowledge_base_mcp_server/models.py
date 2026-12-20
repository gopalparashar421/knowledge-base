from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

DocumentFormat = Literal["pdf", "docx", "pptx", "xlsx", "html", "md", "youtube", "txt"]


class ChunkType(StrEnum):
    SECTION = "section"
    SUBSECTION = "subsection"
    TABLE = "table"
    IMAGE = "image"
    CODE = "code"
    TRANSCRIPT = "transcript"
    REFERENCE = "reference"


class Page(BaseModel):
    """One page (PDF), slide (pptx) or whole document (formats without pages), as markdown."""

    number: int | None = None
    markdown: str


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class Chapter(BaseModel):
    start: float
    title: str


class LoadedDocument(BaseModel):
    source_uri: str
    document_name: str
    document_format: DocumentFormat
    title: str
    pages: list[Page] = Field(default_factory=list)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    chapters: list[Chapter] = Field(default_factory=list)
    source_modified_at: datetime | None = None
    converter: str = ""

    @property
    def is_transcript(self) -> bool:
        return self.document_format == "youtube"


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    parent_id: str | None = None
    prev_id: str | None = None
    next_id: str | None = None
    document_name: str
    document_format: DocumentFormat
    source_uri: str
    title: str
    section_path: list[str]
    heading_level: int
    ordinal: int
    type: ChunkType
    text: str
    embed_text: str
    summary: str | None = None
    tags: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    time_start_s: float | None = None
    time_end_s: float | None = None
    token_count: int
    content_hash: str
    embedding_model: str = ""
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_modified_at: datetime | None = None

    @property
    def citation_url(self) -> str | None:
        if self.document_format == "youtube" and self.time_start_s is not None:
            sep = "&" if "?" in self.source_uri else "?"
            return f"{self.source_uri}{sep}t={int(self.time_start_s)}s"
        if self.source_uri.startswith(("http://", "https://")):
            return self.source_uri
        return None


class ChunkEnrichment(BaseModel):
    """Structured output requested from the chat model for every chunk. Fields are required so
    schema-constrained decoding cannot skip them."""

    tags: list[str] = Field(
        description="5-10 short keyphrases a person would search for to find this passage",
    )
    entities: list[str] = Field(
        description="Named concepts, algorithms, APIs, libraries, people or financial instruments",
    )
    summary: str = Field(description="One sentence summarizing the passage")


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    rerank_score: float | None = None


class Citation(BaseModel):
    n: int
    chunk_id: str
    document_name: str
    section_path: list[str]
    type: ChunkType
    page_start: int | None = None
    page_end: int | None = None
    time_start_s: float | None = None
    url: str | None = None
    source_uri: str
    text: str

    @classmethod
    def from_chunk(cls, n: int, chunk: Chunk) -> Citation:
        return cls(
            n=n,
            chunk_id=chunk.chunk_id,
            document_name=chunk.document_name,
            section_path=chunk.section_path,
            type=chunk.type,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            time_start_s=chunk.time_start_s,
            url=chunk.citation_url,
            source_uri=chunk.source_uri,
            text=chunk.text,
        )


class AnswerTrace(BaseModel):
    intent: str = "lookup"
    domains: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    retries: int = 0
    relevant: int = 0
    grounded: bool | None = None
    fallbacks: list[str] = Field(default_factory=list)


class AnswerPayload(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: Literal["high", "medium", "low"]
    trace: AnswerTrace


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentStatus(StrEnum):
    INDEXED = "indexed"
    SKIPPED = "skipped"
    FAILED = "failed"
