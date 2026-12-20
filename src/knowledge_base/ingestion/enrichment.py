import asyncio
import base64
import logging
import mimetypes
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from knowledge_base.ingestion.tags import canonicalize
from knowledge_base.models import Chunk, ChunkEnrichment, ChunkType

log = logging.getLogger(__name__)

_MAX_INPUT_CHARS = 6000
_IMAGE_REF = re.compile(r"!\[[^\]]*\]\(([^)\s]+)")

ENRICH_SYSTEM = """You index passages for a personal technical knowledge base covering machine \
learning, deep learning, optimization, quantitative finance and exchange API documentation.
Return JSON with:
- tags: 5-10 short keyphrases (1-4 words, lowercase) that someone would type to find this \
passage. Prefer specific technical terms over generic words. No duplicates.
- entities: named concepts, algorithms, models, API endpoints, libraries, people or financial \
instruments mentioned in the passage, in their canonical spelling.
- summary: one factual sentence describing what the passage says. For a table, describe what \
the table lists."""

PUNCTUATE_SYSTEM = """Restore punctuation, capitalization and sentence boundaries in this \
automatic lecture transcript. Do not add, remove, reorder or paraphrase any words. Return only \
the corrected text."""

CAPTION_PROMPT = """Describe this figure from a technical document in 2-3 sentences: what it \
shows, axes or components, and the key takeaway. Do not speculate beyond what is visible."""


class EnrichmentCache(Protocol):
    def get_enrichment(self, key: str) -> dict | None: ...
    def put_enrichment(self, key: str, value: dict) -> None: ...


def yake_keywords(text: str, top: int = 8) -> list[str]:
    import yake

    extractor = yake.KeywordExtractor(lan="en", n=3, top=top * 2, dedupLim=0.7)
    keywords = []
    for kw, _ in extractor.extract_keywords(text):
        words = kw.lower().split()
        if len(set(words)) == len(words):
            keywords.append(kw)
    return keywords[:top]


def _table_header(markdown: str) -> str:
    for line in markdown.splitlines():
        if line.strip().startswith("|"):
            return " ".join(c.strip() for c in line.strip().strip("|").split("|") if c.strip())
    return ""


def _breadcrumb(chunk: Chunk) -> str:
    return chunk.embed_text.split("\n\n", 1)[0]


class Enricher:
    def __init__(
        self,
        llm: BaseChatModel | None,
        cache: EnrichmentCache,
        aliases: Mapping[str, str] | Callable[[], Mapping[str, str]] | None = None,
        vision: BaseChatModel | None = None,
        restore_punctuation: bool = False,
        concurrency: int = 2,
        base_dir: Path | None = None,
    ):
        self.llm = llm
        self.structured = llm.with_structured_output(ChunkEnrichment) if llm else None
        self.cache = cache
        self.aliases = aliases
        self.vision = vision
        self.restore_punctuation = restore_punctuation
        self.base_dir = base_dir
        self._sem = asyncio.Semaphore(concurrency)

    async def enrich(self, chunks: list[Chunk], user_tags: list[str] | None = None) -> list[str]:
        """Fills tags, entities and summary in place. Returns the fallbacks that fired."""
        fallbacks: set[str] = set()

        async def one(chunk: Chunk) -> None:
            async with self._sem:
                await self._enrich_one(chunk, user_tags or [], fallbacks)

        await asyncio.gather(*(one(c) for c in chunks))
        return sorted(fallbacks)

    async def _enrich_one(self, chunk: Chunk, user_tags: list[str], fallbacks: set[str]) -> None:
        if chunk.type == ChunkType.TRANSCRIPT and self.restore_punctuation and self.llm:
            await self._punctuate(chunk, fallbacks)
        if chunk.type == ChunkType.IMAGE and self.vision:
            await self._caption(chunk, fallbacks)

        cached = self.cache.get_enrichment(chunk.content_hash)
        if cached is not None:
            result = ChunkEnrichment.model_validate(cached)
        else:
            result, from_llm = await self._call_llm(chunk, fallbacks)
            if from_llm:
                self.cache.put_enrichment(chunk.content_hash, result.model_dump())

        aliases = self.aliases() if callable(self.aliases) else self.aliases
        chunk.tags = canonicalize([*user_tags, *result.tags], aliases)
        chunk.entities = list(dict.fromkeys(e.strip() for e in result.entities if e.strip()))[:20]
        chunk.summary = result.summary.strip() or None

        if chunk.type == ChunkType.TABLE and chunk.summary:
            header = _table_header(chunk.text)
            chunk.embed_text = f"{_breadcrumb(chunk)}\n\n{chunk.summary}\nColumns: {header}"

    async def _call_llm(self, chunk: Chunk, fallbacks: set[str]) -> tuple[ChunkEnrichment, bool]:
        body = chunk.embed_text[:_MAX_INPUT_CHARS]
        if self.structured is not None:
            try:
                out = await self.structured.ainvoke(
                    [SystemMessage(ENRICH_SYSTEM), HumanMessage(body)]
                )
                if isinstance(out, ChunkEnrichment) and out.tags:
                    return out, True
            except Exception as exc:
                log.warning("Enrichment LLM failed for %s: %s", chunk.chunk_id, exc)
        fallbacks.add("yake_tags")
        return ChunkEnrichment(tags=yake_keywords(body), entities=[], summary=""), False

    async def _punctuate(self, chunk: Chunk, fallbacks: set[str]) -> None:
        key = f"{chunk.content_hash}:punct"
        cached = self.cache.get_enrichment(key)
        crumb, _, body = chunk.embed_text.partition("\n\n")
        if cached is None:
            try:
                msg = await self.llm.ainvoke([SystemMessage(PUNCTUATE_SYSTEM), HumanMessage(body)])
                text = str(msg.content).strip()
                if abs(len(text.split()) - len(body.split())) > 0.2 * len(body.split()):
                    raise ValueError("punctuation changed the word count too much")
                cached = {"text": text}
                self.cache.put_enrichment(key, cached)
            except Exception as exc:
                log.warning("Punctuation restore failed for %s: %s", chunk.chunk_id, exc)
                fallbacks.add("no_punctuation")
                return
        chunk.embed_text = f"{crumb}\n\n{cached['text']}"

    async def _caption(self, chunk: Chunk, fallbacks: set[str]) -> None:
        m = _IMAGE_REF.search(chunk.text)
        if not m:
            return
        path = Path(m.group(1))
        if not path.is_absolute() and self.base_dir is not None:
            path = self.base_dir / path
        if not path.is_file():
            return
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        data = base64.b64encode(path.read_bytes()).decode()
        try:
            msg = await self.vision.ainvoke(
                [
                    HumanMessage(
                        content=[
                            {"type": "text", "text": CAPTION_PROMPT},
                            {"type": "image_url", "image_url": f"data:{mime};base64,{data}"},
                        ]
                    )
                ]
            )
        except Exception as exc:
            log.warning("Image caption failed for %s: %s", chunk.chunk_id, exc)
            fallbacks.add("no_caption")
            return
        caption = str(msg.content).strip()
        if caption:
            chunk.embed_text = f"{_breadcrumb(chunk)}\n\n{caption}"
            chunk.text = f"{chunk.text}\n\n*Figure description:* {caption}"
