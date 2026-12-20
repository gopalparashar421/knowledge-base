"""Retrieval agent: analyze -> (concept expansion) -> hybrid search -> grade -> (rewrite loop)
-> small-to-big expansion -> cited generation -> groundedness check."""

import asyncio
import logging
import re
from typing import Literal, Protocol, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from knowledge_base_mcp_server.models import AnswerPayload, AnswerTrace, Chunk, Citation, SearchHit
from knowledge_base_mcp_server.retrieval import prompts as P
from knowledge_base_mcp_server.retrieval.retriever import HybridRetriever

log = logging.getLogger(__name__)

_GRADE_CHARS = 700
_NEIGHBOUR_CHARS = 1200
_MAX_REWRITE_WORDS = 24
_CITE = re.compile(r"\[(\d+)\]")
NO_RESULTS = "The knowledge base has no passages relevant to this question."


class ConceptExpander(Protocol):
    async def related_concepts(self, terms: list[str], limit: int = 10) -> list[str]: ...


class AskState(TypedDict, total=False):
    question: str
    domains: list[str] | None
    top_k: int
    intent: str
    inferred_domains: list[str]
    tags: list[str]
    rewrites: list[str]
    concepts: list[str]
    queries: list[str]
    hits: list[SearchHit]
    best_hits: list[SearchHit]
    relevant: list[SearchHit]
    retries: int
    context: str
    sources: list[Chunk]
    answer: str
    feedback: list[str]
    gen_attempts: int
    grounded: bool | None
    fallbacks: list[str]


def _sources_block(chunks: list[Chunk], neighbours: dict[str, str] | None = None) -> str:
    parts = []
    for n, c in enumerate(chunks, start=1):
        where = " > ".join([c.document_name, *c.section_path])
        if c.page_start:
            where += f" (p. {c.page_start})"
        if c.time_start_s is not None:
            where += f" (t={int(c.time_start_s)}s)"
        block = f"[{n}] {where}\n{c.text}"
        extra = (neighbours or {}).get(c.chunk_id)
        if extra:
            block += f"\n(Surrounding context, not citable on its own:)\n{extra}"
        parts.append(block)
    return "\n\n---\n\n".join(parts)


class RetrievalAgent:
    def __init__(
        self,
        llm,
        retriever: HybridRetriever,
        known_domains: list[str],
        min_relevant: int = 2,
        max_retries: int = 2,
        concept_expander: ConceptExpander | None = None,
    ):
        self.llm = llm
        self.retriever = retriever
        self.known_domains = known_domains
        self.min_relevant = min_relevant
        self.max_retries = max_retries
        self.concepts = concept_expander
        self._grade_sem = asyncio.Semaphore(4)
        self.app = self._build()

    def _build(self):
        g = StateGraph(AskState)
        g.add_node("analyze", self._analyze)
        g.add_node("expand_concepts", self._expand_concepts)
        g.add_node("search", self._search)
        g.add_node("grade", self._grade)
        g.add_node("rewrite", self._rewrite)
        g.add_node("expand_context", self._expand_context)
        g.add_node("generate", self._generate)
        g.add_node("check", self._check)
        g.add_edge(START, "analyze")
        g.add_conditional_edges("analyze", self._route_intent, ["expand_concepts", "search"])
        g.add_edge("expand_concepts", "search")
        g.add_edge("search", "grade")
        g.add_conditional_edges("grade", self._route_grade, ["rewrite", "expand_context", END])
        g.add_edge("rewrite", "search")
        g.add_edge("expand_context", "generate")
        g.add_conditional_edges("generate", self._route_generate, ["check", END])
        g.add_conditional_edges("check", self._route_check, ["generate", END])
        return g.compile()

    async def ask(
        self, question: str, domains: list[str] | None = None, top_k: int = 8
    ) -> AnswerPayload:
        state = await self.app.ainvoke(
            {
                "question": question,
                "domains": domains or None,
                "top_k": top_k,
                "retries": 0,
                "gen_attempts": 0,
                "fallbacks": [],
            }
        )
        return self._payload(state)

    def _domain_hint(self) -> str:
        if self.known_domains:
            return f"Known domains: {', '.join(self.known_domains)}."
        return "No domains are defined: return an empty domains list."

    # nodes

    async def _analyze(self, state: AskState) -> AskState:
        question = state["question"]
        try:
            out = await self.llm.with_structured_output(P.QueryAnalysis).ainvoke(
                [
                    SystemMessage(P.ANALYZE_SYSTEM.format(domain_hint=self._domain_hint())),
                    HumanMessage(question),
                ]
            )
        except Exception as exc:
            log.warning("Query analysis failed: %s", exc)
            return {
                "intent": "lookup",
                "inferred_domains": [],
                "tags": [],
                "rewrites": [],
                "queries": [question],
                "fallbacks": [*state["fallbacks"], "no_query_analysis"],
            }
        inferred = [d for d in out.domains if d in self.known_domains]
        queries = [question]
        if out.intent != "lookup":
            queries += out.rewrites[:3]
        return {
            "intent": out.intent,
            "inferred_domains": inferred,
            "tags": out.tags[:8],
            "rewrites": out.rewrites[:3],
            "queries": queries,
        }

    def _route_intent(self, state: AskState) -> str:
        if state["intent"] == "multi_hop" and self.concepts is not None and state.get("tags"):
            return "expand_concepts"
        return "search"

    async def _expand_concepts(self, state: AskState) -> AskState:
        try:
            related = await self.concepts.related_concepts(state["tags"], limit=8)
        except Exception as exc:
            log.warning("Concept expansion failed: %s", exc)
            return {"concepts": [], "fallbacks": [*state["fallbacks"], "no_concept_expansion"]}
        return {"concepts": related}

    async def _search(self, state: AskState) -> AskState:
        # Caller-supplied domains are a hard filter; inferred ones are too unreliable to filter on
        # and only steer the tag query.
        domains = state.get("domains")
        tags = [
            *state.get("tags", []),
            *state.get("concepts", []),
            *state.get("inferred_domains", []),
        ]
        hits = await self.retriever.search(
            state["queries"], tags=tags, domains=domains, top_k=state["top_k"]
        )
        return {"hits": hits}

    async def _grade_one(self, question: str, hit: SearchHit) -> bool | None:
        passage = hit.chunk.embed_text[:_GRADE_CHARS]
        async with self._grade_sem:
            try:
                out = await self.llm.with_structured_output(P.PassageGrade).ainvoke(
                    [
                        SystemMessage(P.GRADE_SYSTEM),
                        HumanMessage(f"Question: {question}\n\nPassage:\n{passage}"),
                    ]
                )
                return bool(out.relevant)
            except Exception as exc:
                log.warning("Grading failed for %s: %s", hit.chunk.chunk_id, exc)
                return None

    async def _grade(self, state: AskState) -> AskState:
        hits = state["hits"]
        if not hits:
            return {"relevant": []}
        verdicts = await asyncio.gather(*(self._grade_one(state["question"], h) for h in hits))
        if all(v is None for v in verdicts):
            return {"relevant": hits, "fallbacks": [*state["fallbacks"], "no_grading"]}
        # An ungraded passage is kept: dropping evidence is worse than keeping some noise.
        relevant = [h for h, v in zip(hits, verdicts, strict=True) if v is not False]
        previous = state.get("relevant") or []
        if state.get("retries", 0) > 0 and len(previous) > len(relevant):
            # A rewrite that found less evidence must not discard what the original query found.
            return {"relevant": previous, "hits": state.get("best_hits", hits)}
        return {"relevant": relevant, "best_hits": hits}

    def _needed(self, state: AskState) -> int:
        """A lookup is usually answered by one passage; broader questions need corroboration."""
        need = 1 if state.get("intent") == "lookup" else self.min_relevant
        return min(need, len(state["hits"]) or 1)

    def _route_grade(self, state: AskState) -> str:
        if len(state["relevant"]) < self._needed(state) and state["retries"] < self.max_retries:
            return "rewrite"
        if not state["relevant"] and not state["hits"]:
            return END
        return "expand_context"

    async def _rewrite(self, state: AskState) -> AskState:
        previous = state["queries"]
        try:
            out = await self.llm.with_structured_output(P.QueryRewrite).ainvoke(
                [
                    SystemMessage(P.REWRITE_SYSTEM.format(previous="; ".join(previous))),
                    HumanMessage(state["question"]),
                ]
            )
            query = " ".join(out.query.split()[:_MAX_REWRITE_WORDS])
        except Exception as exc:
            log.warning("Rewrite failed: %s", exc)
            query = ""
        new_queries = [state["question"], query] if query else [state["question"]]
        return {
            "queries": new_queries,
            "retries": state["retries"] + 1,
            "fallbacks": state["fallbacks"] if query else [*state["fallbacks"], "no_rewrite"],
        }

    async def _expand_context(self, state: AskState) -> AskState:
        chosen = state["relevant"] or state["hits"][: max(2, self.min_relevant)]
        chunks = [h.chunk for h in chosen][: state["top_k"]]
        neighbours: dict[str, str] = {}
        ids = {c.chunk_id for c in chunks}
        for c in chunks[:4]:
            around = await self.retriever.neighbours(c, "all")
            texts = [
                n.text
                for key in ("parent", "prev", "next")
                if (n := around.get(key)) is not None and n.chunk_id not in ids
            ]
            if texts:
                neighbours[c.chunk_id] = "\n\n".join(texts)[:_NEIGHBOUR_CHARS]
        return {"sources": chunks, "context": _sources_block(chunks, neighbours)}

    async def _generate(self, state: AskState) -> AskState:
        messages = [
            SystemMessage(P.GENERATE_SYSTEM),
            HumanMessage(f"Sources:\n\n{state['context']}\n\nQuestion: {state['question']}"),
        ]
        if state.get("feedback"):
            messages.append(
                HumanMessage(P.GENERATE_FEEDBACK.format(claims="\n".join(state["feedback"])))
            )
        try:
            msg = await self.llm.ainvoke(messages)
            answer = str(msg.content).strip()
        except Exception as exc:
            log.warning("Generation failed: %s", exc)
            return {
                "answer": "",
                "gen_attempts": state["gen_attempts"] + 1,
                "fallbacks": [*state["fallbacks"], "no_generation"],
            }
        return {"answer": answer, "gen_attempts": state["gen_attempts"] + 1}

    def _route_generate(self, state: AskState) -> str:
        return "check" if state.get("answer") else END

    async def _check(self, state: AskState) -> AskState:
        try:
            out = await self.llm.with_structured_output(P.Groundedness).ainvoke(
                [
                    SystemMessage(P.GROUNDED_SYSTEM),
                    HumanMessage(f"Sources:\n\n{state['context']}\n\nAnswer:\n{state['answer']}"),
                ]
            )
        except Exception as exc:
            log.warning("Groundedness check failed: %s", exc)
            return {"grounded": None, "fallbacks": [*state["fallbacks"], "no_groundedness_check"]}
        return {"grounded": out.grounded, "feedback": out.unsupported_claims}

    def _route_check(self, state: AskState) -> str:
        if state.get("grounded") is False and state["gen_attempts"] < 2:
            return "generate"
        return END

    # output

    def _payload(self, state: AskState) -> AnswerPayload:
        trace = AnswerTrace(
            intent=state.get("intent", "lookup"),
            domains=state.get("domains") or state.get("inferred_domains", []),
            queries=state.get("queries", []),
            concepts=state.get("concepts", []),
            retries=state.get("retries", 0),
            relevant=len(state.get("relevant", [])),
            grounded=state.get("grounded"),
            fallbacks=state.get("fallbacks", []),
        )
        sources = state.get("sources", [])
        if not sources:
            return AnswerPayload(answer=NO_RESULTS, citations=[], confidence="low", trace=trace)

        answer = state.get("answer", "")
        all_citations = [Citation.from_chunk(n, c) for n, c in enumerate(sources, start=1)]
        if not answer:
            answer = (
                "The language model is unavailable; the most relevant passages are cited below."
            )
            return AnswerPayload(
                answer=answer, citations=all_citations, confidence="low", trace=trace
            )

        cited = {int(n) for n in _CITE.findall(answer)}
        citations = [c for c in all_citations if c.n in cited]
        if not citations and trace.relevant > 0:
            citations = all_citations
        relevant = trace.relevant
        needed = 1 if trace.intent == "lookup" else self.min_relevant
        if trace.grounded is True and relevant >= needed and trace.retries == 0:
            confidence: Literal["high", "medium", "low"] = "high"
        elif trace.grounded is not False and relevant >= 1:
            confidence = "medium"
        else:
            confidence = "low"
        return AnswerPayload(answer=answer, citations=citations, confidence=confidence, trace=trace)
