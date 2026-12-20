"""Structure-aware chunking over markdown: headings define sections, atomic blocks (tables, code,
math, lists) are never split, sections are packed without overlap, and undersized pieces are
merged into siblings. Transcripts are packed into time windows instead."""

import hashlib
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from markdown_it import MarkdownIt

from knowledge_base_mcp_server.ingestion.cleaning import (
    alpha_ratio,
    clean_segments,
    estimate_tokens,
    is_back_matter,
    to_embed_body,
)
from knowledge_base_mcp_server.models import Chunk, ChunkType, LoadedDocument, TranscriptSegment

SentenceEmbedder = Callable[[list[str]], Sequence[Sequence[float]]]

_MIN_EMBED_TOKENS = 20
_MIN_ALPHA_RATIO = 0.5
_UTTERANCE_SECONDS = 10.0
_IMAGE_ONLY = re.compile(r"^\s*!\[([^\]]*)\]\([^)]*\)\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")
_ATOMIC_KINDS = {ChunkType.TABLE, ChunkType.CODE, ChunkType.IMAGE}

_md = MarkdownIt("commonmark").enable("table")


def make_doc_id(source_uri: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, source_uri.strip().lower()))


def make_chunk_id(doc_id: str, ordinal: int, section_path: list[str]) -> str:
    return str(uuid.uuid5(uuid.UUID(doc_id), f"{ordinal}:{'/'.join(section_path)}"))


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


@dataclass
class Block:
    kind: str  # heading | paragraph | list | table | code | math | image | html
    markdown: str
    level: int = 0
    page: int | None = None

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.markdown)


def parse_blocks(markdown: str, page: int | None = None) -> list[Block]:
    tokens = _md.parse(markdown)
    lines = markdown.splitlines()
    blocks: list[Block] = []
    for i, tok in enumerate(tokens):
        if tok.level != 0 or tok.map is None or tok.nesting < 0:
            continue
        source = "\n".join(lines[tok.map[0] : tok.map[1]]).strip()
        if not source:
            continue
        match tok.type:
            case "heading_open":
                title = tokens[i + 1].content.strip() if i + 1 < len(tokens) else source
                blocks.append(Block("heading", title, level=int(tok.tag[1]), page=page))
            case "table_open":
                blocks.append(Block("table", source, page=page))
            case "fence" | "code_block":
                blocks.append(Block("code", source, page=page))
            case "bullet_list_open" | "ordered_list_open":
                blocks.append(Block("list", source, page=page))
            case "html_block":
                if not source.startswith("<!--"):
                    blocks.append(Block("html", source, page=page))
            case "hr":
                continue
            case _:
                if source.startswith("$$"):
                    kind = "math"
                elif _IMAGE_ONLY.match(source):
                    kind = "image"
                else:
                    kind = "paragraph"
                blocks.append(Block(kind, source, page=page))
    return blocks


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _pack(pieces: list[str], max_tokens: int) -> list[str]:
    out: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        t = estimate_tokens(piece)
        if current and size + t > max_tokens:
            out.append(" ".join(current))
            current, size = [], 0
        current.append(piece)
        size += t
    if current:
        out.append(" ".join(current))
    return out


def _cosine_distances(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    m = np.asarray(vectors, dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    return 1.0 - np.sum(m[:-1] * m[1:], axis=1)


def semantic_split(
    text: str,
    max_tokens: int,
    embedder: SentenceEmbedder | None = None,
    percentile: float = 90.0,
) -> list[str]:
    """Split an oversized paragraph where adjacent sentences are least similar, then pack.
    Without an embedder this is plain sentence packing."""
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        words = text.split()
        step = max(1, int(max_tokens / 1.3))
        return [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
    if embedder is None or len(sentences) < 3:
        return _pack(sentences, max_tokens)
    distances = _cosine_distances(embedder(sentences))
    threshold = float(np.percentile(distances, percentile))
    groups: list[list[str]] = [[sentences[0]]]
    for sentence, dist in zip(sentences[1:], distances, strict=True):
        if dist > threshold:
            groups.append([])
        groups[-1].append(sentence)
    out: list[str] = []
    for group in groups:
        out.extend(_pack(group, max_tokens))
    return out


@dataclass
class Draft:
    section_path: list[str]
    heading_level: int
    parts: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    kind: ChunkType | None = None
    reference: bool = False
    time_start: float | None = None
    time_end: float | None = None
    embed_override: str | None = None

    @property
    def tokens(self) -> int:
        return estimate_tokens("\n\n".join(self.parts))

    def add(self, markdown: str, page: int | None) -> None:
        self.parts.append(markdown)
        if page is not None:
            self.pages.append(page)


def _common_prefix(a: list[str], b: list[str]) -> list[str]:
    out = []
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        out.append(x)
    return out


def _mergeable(a: Draft, b: Draft, max_tokens: int) -> bool:
    if a.kind in _ATOMIC_KINDS or b.kind in _ATOMIC_KINDS or a.reference != b.reference:
        return False
    if a.tokens + b.tokens > max_tokens:
        return False
    common = len(_common_prefix(a.section_path, b.section_path))
    return common >= min(len(a.section_path), len(b.section_path)) - 1


def _merge(first: Draft, second: Draft) -> Draft:
    path = _common_prefix(first.section_path, second.section_path)
    return Draft(
        section_path=path,
        heading_level=min(first.heading_level, second.heading_level),
        parts=first.parts + second.parts,
        pages=first.pages + second.pages,
        reference=first.reference,
    )


def _merge_pass(drafts: list[Draft], below: int, max_tokens: int) -> list[Draft]:
    i = 0
    while i < len(drafts):
        d = drafts[i]
        if d.kind in _ATOMIC_KINDS or d.tokens >= below:
            i += 1
            continue
        if i + 1 < len(drafts) and _mergeable(d, drafts[i + 1], max_tokens):
            drafts[i + 1] = _merge(d, drafts[i + 1])
            del drafts[i]
        elif i > 0 and _mergeable(drafts[i - 1], d, max_tokens):
            drafts[i - 1] = _merge(drafts[i - 1], d)
            del drafts[i]
        else:
            i += 1
    return drafts


def merge_small(drafts: list[Draft], min_tokens: int, max_tokens: int) -> list[Draft]:
    """Merge undersized drafts into a neighbour within max_tokens; fragments that would be
    dropped by the quality filter may overflow max_tokens by half rather than be lost."""
    drafts = _merge_pass(list(drafts), min_tokens, max_tokens)
    return _merge_pass(drafts, _MIN_EMBED_TOKENS + 5, int(max_tokens * 1.5))


class StructureChunker:
    def __init__(
        self,
        min_tokens: int = 50,
        max_tokens: int = 450,
        embedder: SentenceEmbedder | None = None,
        breakpoint_percentile: float = 90.0,
        transcript_min_seconds: float = 60.0,
        transcript_max_seconds: float = 180.0,
    ):
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.embedder = embedder
        self.percentile = breakpoint_percentile
        self.t_min = transcript_min_seconds
        self.t_max = transcript_max_seconds

    def chunk(self, doc: LoadedDocument, doc_id: str, domains: list[str]) -> list[Chunk]:
        drafts = self._transcript_drafts(doc) if doc.is_transcript else self._markdown_drafts(doc)
        return self._to_chunks(drafts, doc, doc_id, domains)

    # markdown documents

    def _markdown_drafts(self, doc: LoadedDocument) -> list[Draft]:
        blocks = [b for page in doc.pages for b in parse_blocks(page.markdown, page.number)]
        drafts: list[Draft] = []
        stack: list[tuple[int, str]] = []
        body: list[Block] = []
        heading_line: str | None = None

        def flush() -> None:
            path = [title for _, title in stack]
            level = stack[-1][0] if stack else 0
            reference = any(is_back_matter(t) for t in path)
            drafts.extend(self._pack_section(body, path, level, reference, heading_line))

        for block in blocks:
            if block.kind == "heading":
                if body:
                    flush()
                body = []
                while stack and stack[-1][0] >= block.level:
                    stack.pop()
                stack.append((block.level, block.markdown))
                heading_line = f"{'#' * block.level} {block.markdown}"
            else:
                body.append(block)
        if body:
            flush()
        return merge_small(drafts, self.min_tokens, self.max_tokens)

    def _pack_section(
        self,
        body: list[Block],
        path: list[str],
        level: int,
        reference: bool,
        heading_line: str | None,
    ) -> list[Draft]:
        out: list[Draft] = []

        def new_draft(kind: ChunkType | None = None) -> Draft:
            return Draft(section_path=path, heading_level=level, kind=kind, reference=reference)

        current = new_draft()
        if heading_line and path:
            current.parts.append(heading_line)

        def flush_current() -> None:
            nonlocal current
            if any(not p.startswith("#") for p in current.parts):
                out.append(current)
            current = new_draft()

        for block in body:
            atomic_kind = {"table": ChunkType.TABLE, "image": ChunkType.IMAGE}.get(block.kind)
            if block.kind == "code" and block.tokens > self.max_tokens:
                atomic_kind = ChunkType.CODE
            if atomic_kind is not None:
                flush_current()
                d = new_draft(atomic_kind)
                d.add(block.markdown, block.page)
                out.append(d)
                continue
            if block.kind == "paragraph" and block.tokens > self.max_tokens:
                pieces = semantic_split(
                    block.markdown, self.max_tokens, self.embedder, self.percentile
                )
            else:
                pieces = [block.markdown]
            for piece in pieces:
                if current.parts and current.tokens + estimate_tokens(piece) > self.max_tokens:
                    flush_current()
                current.add(piece, block.page)
        flush_current()
        return out

    # transcripts

    def _transcript_drafts(self, doc: LoadedDocument) -> list[Draft]:
        segments = _utterances(clean_segments(doc.segments))
        if not segments:
            return []
        chapters = doc.chapters or []
        groups: list[tuple[str | None, list[TranscriptSegment]]] = []
        if chapters:
            bounds = [c.start for c in chapters[1:]] + [float("inf")]
            for chapter, end in zip(chapters, bounds, strict=True):
                segs = [s for s in segments if chapter.start <= s.start < end]
                if segs:
                    groups.append((chapter.title, segs))
        else:
            groups.append((None, segments))

        drafts: list[Draft] = []
        for title, segs in groups:
            path = [title] if title else []
            for window in self._windows(segs):
                start, end = window[0].start, window[-1].end
                raw = " ".join(
                    s.text.replace("\n", " ") for s in doc.segments if start <= s.start < end
                )
                drafts.append(
                    Draft(
                        section_path=path,
                        heading_level=2 if title else 0,
                        parts=[raw],
                        kind=ChunkType.TRANSCRIPT,
                        time_start=start,
                        time_end=end,
                        embed_override=" ".join(s.text for s in window),
                    )
                )
        return drafts

    def _windows(self, segs: list[TranscriptSegment]) -> list[list[TranscriptSegment]]:
        distances = None
        if self.embedder is not None and len(segs) > 2:
            distances = _cosine_distances(self.embedder([s.text for s in segs]))
        windows: list[list[TranscriptSegment]] = []
        start = 0
        for j in range(len(segs)):
            duration = segs[j].end - segs[start].start
            tokens = estimate_tokens(" ".join(s.text for s in segs[start : j + 1]))
            if duration < self.t_max and tokens < self.max_tokens:
                continue
            cut = j if j > start else j + 1
            if distances is not None:
                candidates = [
                    k
                    for k in range(start + 1, cut + 1)
                    if segs[k - 1].end - segs[start].start >= self.t_min
                ]
                if candidates:
                    cut = max(candidates, key=lambda k: distances[k - 1])
            windows.append(segs[start:cut])
            start = cut
        if start < len(segs):
            tail = segs[start:]
            if windows and tail[-1].end - tail[0].start < self.t_min:
                combined = windows.pop() + tail
                if combined[-1].end - combined[0].start > self.t_max and len(combined) > 1:
                    mid_time = (combined[0].start + combined[-1].end) / 2
                    k = next(i for i, s in enumerate(combined) if s.start >= mid_time) or 1
                    windows.extend([combined[:k], combined[k:]])
                else:
                    windows.append(combined)
            else:
                windows.append(tail)
        return windows

    # drafts to chunks

    def _to_chunks(
        self, drafts: list[Draft], doc: LoadedDocument, doc_id: str, domains: list[str]
    ) -> list[Chunk]:
        kept: list[tuple[Draft, str, str]] = []
        for d in drafts:
            text = "\n\n".join(d.parts).strip()
            body_parts = [
                p for p in d.parts if not (d.section_path and p.lstrip("# ") == d.section_path[-1])
            ]
            body = to_embed_body(d.embed_override or "\n\n".join(body_parts))
            if d.kind not in _ATOMIC_KINDS:
                if (
                    estimate_tokens(body) < _MIN_EMBED_TOKENS
                    or alpha_ratio(body) < _MIN_ALPHA_RATIO
                ):
                    continue
            elif not body.strip():
                continue
            kept.append((d, text, body))

        chunks: list[Chunk] = []
        first_by_path: dict[tuple[str, ...], str] = {}
        for ordinal, (d, text, body) in enumerate(kept):
            chunk_id = make_chunk_id(doc_id, ordinal, d.section_path)
            first_by_path.setdefault(tuple(d.section_path), chunk_id)
            path = d.section_path
            if path and path[0].strip().lower() == doc.title.strip().lower():
                path = path[1:]
            breadcrumb = " > ".join([doc.title, *path])
            if d.reference:
                ctype = ChunkType.REFERENCE
            elif d.kind is not None:
                ctype = d.kind
            else:
                ctype = ChunkType.SECTION if d.heading_level <= 2 else ChunkType.SUBSECTION
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    document_name=doc.document_name,
                    document_format=doc.document_format,
                    source_uri=doc.source_uri,
                    title=d.section_path[-1] if d.section_path else doc.title,
                    section_path=d.section_path,
                    heading_level=d.heading_level,
                    ordinal=ordinal,
                    type=ctype,
                    text=text,
                    embed_text=f"{breadcrumb}\n\n{body}",
                    domains=domains,
                    page_start=min(d.pages) if d.pages else None,
                    page_end=max(d.pages) if d.pages else None,
                    time_start_s=d.time_start,
                    time_end_s=d.time_end,
                    token_count=estimate_tokens(body),
                    content_hash=content_hash(body),
                    source_modified_at=doc.source_modified_at,
                )
            )
        for i, chunk in enumerate(chunks):
            chunk.prev_id = chunks[i - 1].chunk_id if i > 0 else None
            chunk.next_id = chunks[i + 1].chunk_id if i + 1 < len(chunks) else None
            if chunk.section_path:
                parent = first_by_path.get(tuple(chunk.section_path[:-1]))
                chunk.parent_id = parent if parent != chunk.chunk_id else None
        return chunks


def _utterances(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Caption lines are 2-5 seconds long; group them into ~10 second utterances so windowing
    and semantic distances work on meaningful units."""
    out: list[TranscriptSegment] = []
    for seg in segments:
        if out and out[-1].end - out[-1].start < _UTTERANCE_SECONDS:
            last = out[-1]
            out[-1] = TranscriptSegment(
                start=last.start, end=max(last.end, seg.end), text=f"{last.text} {seg.text}"
            )
        else:
            out.append(seg)
    return out
