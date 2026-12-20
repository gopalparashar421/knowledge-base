import asyncio
import logging
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from knowledge_base_mcp_server.models import SearchHit

log = logging.getLogger(__name__)

_MAX_PASSAGE_CHARS = 2000


class Reranker(Protocol):
    name: str

    async def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


class CrossEncoderReranker:
    """Cross-encoder scoring of (query, passage) pairs, run in-process since Ollama does not
    serve rerankers."""

    name = "cross-encoder"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def _score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._load().predict([(query, p) for p in passages])]

    async def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        passages = [h.chunk.embed_text[:_MAX_PASSAGE_CHARS] for h in hits]
        scores = await asyncio.to_thread(self._score, query, passages)
        for hit, score in zip(hits, scores, strict=True):
            hit.rerank_score = score
        return sorted(hits, key=lambda h: h.rerank_score, reverse=True)[:top_k]


class _Ranking(BaseModel):
    ranking: list[int] = Field(description="Passage numbers, most relevant first")


_LISTWISE_SYSTEM = """Rank the numbered passages by how well they answer the query. Return the \
passage numbers, most relevant first. Omit passages that are irrelevant."""


class LLMReranker:
    """Listwise reranking with the chat model; used when sentence-transformers is unavailable."""

    name = "llm-listwise"

    def __init__(self, llm, max_candidates: int = 20):
        self.structured = llm.with_structured_output(_Ranking)
        self.max_candidates = max_candidates

    async def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        candidates = hits[: self.max_candidates]
        listing = "\n\n".join(
            f"[{i}] {h.chunk.embed_text[:600]}" for i, h in enumerate(candidates, start=1)
        )
        out = await self.structured.ainvoke(
            [SystemMessage(_LISTWISE_SYSTEM), HumanMessage(f"Query: {query}\n\n{listing}")]
        )
        order = [i - 1 for i in dict.fromkeys(out.ranking) if 1 <= i <= len(candidates)]
        ranked = [candidates[i] for i in order]
        ranked += [h for i, h in enumerate(candidates) if i not in set(order)]
        for pos, hit in enumerate(ranked):
            hit.rerank_score = float(len(ranked) - pos)
        return ranked[:top_k]


def build_reranker(enabled: bool, model_name: str, llm=None) -> Reranker | None:
    if not enabled:
        return None
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        if llm is None:
            return None
        log.info("sentence-transformers not installed; using listwise LLM reranking")
        return LLMReranker(llm)
    return CrossEncoderReranker(model_name)
