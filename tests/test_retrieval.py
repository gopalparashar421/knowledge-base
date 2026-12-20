import pytest
from fakes import FakeLLM

from knowledge_base_mcp_server.models import SearchHit
from knowledge_base_mcp_server.retrieval import prompts as P
from knowledge_base_mcp_server.retrieval.graph import NO_RESULTS, RetrievalAgent
from knowledge_base_mcp_server.retrieval.retriever import HybridRetriever, rrf_fuse

DOMAINS = ["delta-exchange-api", "optimization"]


@pytest.fixture
async def indexed(tmp_path, pipeline):
    md = tmp_path / "delta.md"
    md.write_text(
        "# Delta Exchange API\n\n## Authentication\n\n"
        + "Requests are signed with HMAC SHA256 over method, timestamp, path and body; the "
        "signature and api-key are sent as headers. Signatures expire after five seconds. "
        * 3
        + "\n\n## Place Order\n\n"
        + "The place order endpoint accepts product_id, size, side, limit_price and order_type. "
        "Bracket orders attach stop loss and take profit legs to the entry order. " * 3,
        encoding="utf-8",
    )
    result = await pipeline.ingest(str(md), ["delta-exchange-api"])
    assert result["chunks"] == 2
    return result


@pytest.fixture
def retriever(store, embeddings, sparse, registry):
    return HybridRetriever(store, embeddings, sparse, aliases=registry.aliases)


HITS_PER_ROUND = 2  # the indexed document has exactly two chunks


def _llm(rounds, answer="Bracket orders attach stop loss and take profit legs [1].", grounded=None):
    """rounds: for each grading round, the section titles the grader calls relevant."""
    grounded = list(grounded or [True])
    graded = []

    def grade(prompt: str) -> P.PassageGrade:
        round_ = rounds[min(len(graded) // HITS_PER_ROUND, len(rounds) - 1)]
        graded.append(prompt)
        return P.PassageGrade(relevant=any(f"> {title}" in prompt for title in round_))

    return FakeLLM(
        structured={
            P.QueryAnalysis: lambda p: P.QueryAnalysis(
                intent="lookup",
                domains=["delta-exchange-api", "bogus"],
                tags=["bracket order"],
                rewrites=[],
            ),
            P.PassageGrade: grade,
            P.QueryRewrite: lambda p: P.QueryRewrite(query="bracket order stop loss take profit"),
            P.Groundedness: lambda p: P.Groundedness(
                grounded=grounded.pop(0) if grounded else True, unsupported_claims=["x"]
            ),
        },
        text_handler=lambda p: answer,
    )


BOTH = {"Place Order", "Authentication"}


async def test_happy_path_returns_cited_answer(indexed, retriever):
    llm = _llm([BOTH])
    agent = RetrievalAgent(llm, retriever, DOMAINS)
    out = await agent.ask("How do bracket orders work?", top_k=4)
    assert "[1]" in out.answer
    assert out.confidence == "high"
    assert [c.n for c in out.citations] == [1]
    assert out.citations[0].text
    assert out.trace.domains == ["delta-exchange-api"]
    assert out.trace.retries == 0 and out.trace.grounded is True


async def test_low_relevance_triggers_rewrite(indexed, retriever):
    llm = _llm([set(), BOTH])
    out = await RetrievalAgent(llm, retriever, DOMAINS).ask("bracket?", top_k=4)
    assert out.trace.retries == 1
    assert "bracket order stop loss take profit" in out.trace.queries
    assert out.confidence == "medium"


async def test_worse_rewrite_keeps_earlier_evidence(indexed, retriever):
    llm = _llm([{"Place Order"}, set()])
    llm.structured[P.QueryAnalysis] = lambda p: P.QueryAnalysis(
        intent="conceptual", domains=[], tags=[], rewrites=[]
    )
    out = await RetrievalAgent(llm, retriever, DOMAINS).ask("bracket orders", top_k=4)
    assert out.trace.retries == 2
    assert out.trace.relevant == 1
    assert out.citations[0].section_path[-1] == "Place Order"


async def test_lookup_needs_one_relevant_passage(indexed, retriever):
    llm = _llm([{"Place Order"}])
    out = await RetrievalAgent(llm, retriever, DOMAINS).ask("bracket orders", top_k=4)
    assert out.trace.retries == 0 and out.confidence == "high"


async def test_ungrounded_answer_is_regenerated_once(indexed, retriever):
    llm = _llm([BOTH], grounded=[False, True])
    out = await RetrievalAgent(llm, retriever, DOMAINS).ask("bracket orders", top_k=4)
    text_calls = [c for c in llm.calls if c[0] == "text"]
    assert len(text_calls) == 2
    assert "not supported" in text_calls[1][1]
    assert out.trace.grounded is True


async def test_llm_down_returns_passages(indexed, retriever):
    def boom(prompt):
        raise RuntimeError("ollama down")

    llm = FakeLLM(structured={}, text_handler=boom)
    out = await RetrievalAgent(llm, retriever, DOMAINS).ask("bracket order stop loss", top_k=2)
    assert out.confidence == "low"
    assert out.citations
    assert {"no_query_analysis", "no_grading", "no_generation"} <= set(out.trace.fallbacks)


class Expander:
    def __init__(self, related=None, fail=False):
        self.related, self.fail, self.seen = related or [], fail, []

    async def related_concepts(self, terms, limit=10):
        self.seen.append(terms)
        if self.fail:
            raise RuntimeError("neo4j down")
        return self.related


def _multi_hop(llm):
    llm.structured[P.QueryAnalysis] = lambda p: P.QueryAnalysis(
        intent="multi_hop", domains=[], tags=["bracket order"], rewrites=[]
    )
    return llm


async def test_multi_hop_expands_concepts(indexed, retriever):
    expander = Expander(["stop loss", "take profit"])
    agent = RetrievalAgent(_multi_hop(_llm([BOTH])), retriever, DOMAINS, concept_expander=expander)
    out = await agent.ask("How do bracket orders relate to signing?", top_k=4)
    assert expander.seen == [["bracket order"]]
    assert out.trace.concepts == ["stop loss", "take profit"]
    assert out.confidence == "high"


async def test_concept_expansion_skipped_for_lookup(indexed, retriever):
    expander = Expander(["stop loss"])
    agent = RetrievalAgent(_llm([BOTH]), retriever, DOMAINS, concept_expander=expander)
    out = await agent.ask("bracket orders", top_k=4)
    assert expander.seen == [] and out.trace.concepts == []


async def test_concept_expansion_failure_degrades(indexed, retriever):
    agent = RetrievalAgent(
        _multi_hop(_llm([BOTH])), retriever, DOMAINS, concept_expander=Expander(fail=True)
    )
    out = await agent.ask("bracket orders and signing", top_k=4)
    assert "no_concept_expansion" in out.trace.fallbacks
    assert out.citations


async def test_empty_knowledge_base(retriever):
    out = await RetrievalAgent(_llm([set()]), retriever, DOMAINS).ask("anything")
    assert out.answer == NO_RESULTS and out.confidence == "low"


async def test_domain_filter_is_hard(indexed, retriever):
    hits = await retriever.search(["bracket order"], domains=["optimization"])
    assert hits == []
    hits = await retriever.search(["bracket order"], domains=["delta-exchange-api"])
    assert hits[0].chunk.title == "Place Order"


async def test_reranker_is_applied(indexed, store, embeddings, sparse):
    class Reverse:
        name = "reverse"

        async def rerank(self, query, hits, top_k):
            for i, h in enumerate(hits):
                h.rerank_score = float(i)
            return list(reversed(hits))[:top_k]

    base = HybridRetriever(store, embeddings, sparse)
    plain = await base.search(["bracket order"], top_k=2)
    reranked = await HybridRetriever(store, embeddings, sparse, reranker=Reverse()).search(
        ["bracket order"], top_k=2
    )
    assert [h.chunk.chunk_id for h in reranked] == [h.chunk.chunk_id for h in reversed(plain)]


async def test_neighbours(indexed, retriever, store):
    chunks = await store.doc_chunks(indexed["doc_id"])
    around = await retriever.neighbours(chunks[1], "siblings")
    assert around["prev"].chunk_id == chunks[0].chunk_id and around["next"] is None


def test_rrf_fuse_rewards_agreement():
    from tests_support import hit

    a, b, c = hit("a"), hit("b"), hit("c")
    fused = rrf_fuse([[a, b, c], [b, a], [b]])
    assert [h.chunk.chunk_id for h in fused] == ["b", "a", "c"]
    assert isinstance(fused[0], SearchHit)
