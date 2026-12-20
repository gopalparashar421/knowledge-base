import math
from pathlib import Path

import pytest
from tests_support import chunk

from knowledge_base_mcp_server.config import Settings
from knowledge_base_mcp_server.eval.metrics import (
    ExpectedRef,
    GoldenItem,
    load_golden,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    relevance,
)
from knowledge_base_mcp_server.eval.run import evaluate_retrieval, format_table, ship_decisions
from knowledge_base_mcp_server.jobs import JobRunner
from knowledge_base_mcp_server.retrieval.graph import RetrievalAgent
from knowledge_base_mcp_server.retrieval.retriever import HybridRetriever
from knowledge_base_mcp_server.services import Services


def test_expected_ref_matching():
    c = chunk("x", document_name="api.pdf", section_path=["API", "Place Order"], text="Limit price")
    assert ExpectedRef(doc="api.pdf", section="place order").matches(c)
    assert ExpectedRef(contains="limit PRICE").matches(c)
    assert not ExpectedRef(doc="api.pdf", section="Auth").matches(c)
    with pytest.raises(ValueError):
        ExpectedRef()


def test_rank_metrics():
    rel = [False, True, False, True]
    assert reciprocal_rank(rel) == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(rel, 2, 4) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert ndcg_at_k([True, True], 2, 2) == pytest.approx(1.0)
    chunks = [chunk("a", section_path=["A"]), chunk("b", section_path=["B"])]
    expected = [ExpectedRef(section="B"), ExpectedRef(section="C")]
    assert recall_at_k(chunks, expected, 2) == 0.5
    assert relevance(chunks, expected) == [False, True]


def test_example_golden_file_parses():
    items = load_golden(Path(__file__).parents[1] / "eval" / "golden.example.jsonl")
    assert len(items) >= 8
    assert {i.type for i in items} == {"lookup", "conceptual", "multi_hop"}


async def test_ablation_runs_on_indexed_docs(
    tmp_path, registry, store, embeddings, sparse, pipeline
):
    md = tmp_path / "opt.md"
    md.write_text(
        "# Optimization\n\n## Momentum\n\n"
        + "Momentum accumulates an exponentially decaying average of past gradients, the heavy "
        "ball method, which damps oscillations across narrow valleys. "
        * 3
        + "\n\n## Newton\n\n"
        + "Newton's method multiplies the gradient by the inverse Hessian and converges "
        "quadratically near a strict local minimum of a smooth function. " * 3,
        encoding="utf-8",
    )
    await pipeline.ingest(str(md), ["optimization"])
    retriever = HybridRetriever(store, embeddings, sparse, aliases=registry.aliases)
    services = Services(
        settings=Settings(),
        registry=registry,
        qdrant=store.client,
        store=store,
        pipeline=pipeline,
        retriever=retriever,
        agent=RetrievalAgent(None, retriever, ["optimization"]),
        jobs=JobRunner(registry, pipeline),
    )
    items = [
        GoldenItem(
            question="heavy ball momentum",
            type="lookup",
            expected=[ExpectedRef(section="Momentum")],
        ),
        GoldenItem(
            question="inverse Hessian quadratic convergence",
            type="conceptual",
            expected=[ExpectedRef(section="Newton")],
        ),
    ]
    report = await evaluate_retrieval(
        services, items, ["dense", "hybrid", "hybrid_rerank", "hybrid_rerank_graph"], k=2
    )
    assert set(report) == {"dense", "hybrid"}
    assert report["hybrid"]["overall"]["recall"] == 1.0
    assert report["hybrid"]["overall"]["mrr"] == 1.0
    assert "| hybrid |" in format_table(report, 2)
    assert ship_decisions(report) == []
