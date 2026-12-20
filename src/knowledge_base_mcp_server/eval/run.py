"""Retrieval ablations and answer metrics over a golden question set.

knowledge-base-mcp-server-eval eval/golden.jsonl --k 10
knowledge-base-mcp-server-eval eval/golden.jsonl --configs hybrid,hybrid_rerank --answers
"""

import argparse
import asyncio
import json
import logging
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from knowledge_base_mcp_server.config import Settings, get_settings
from knowledge_base_mcp_server.eval.metrics import (
    GoldenItem,
    load_golden,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    relevance,
)
from knowledge_base_mcp_server.ingestion.enrichment import yake_keywords
from knowledge_base_mcp_server.services import Services, build_services
from knowledge_base_mcp_server.storage.lancedb_store import ALL_BRANCHES, BM25_TEXT, DENSE

log = logging.getLogger(__name__)

CONFIGS: dict[str, dict[str, Any]] = {
    "dense": {"branches": (DENSE,), "rerank": False, "graph": False, "tags": False},
    "dense_bm25": {"branches": (DENSE, BM25_TEXT), "rerank": False, "graph": False, "tags": False},
    "hybrid": {"branches": ALL_BRANCHES, "rerank": False, "graph": False, "tags": True},
    "hybrid_rerank": {"branches": ALL_BRANCHES, "rerank": True, "graph": False, "tags": True},
    "hybrid_rerank_graph": {"branches": ALL_BRANCHES, "rerank": True, "graph": True, "tags": True},
}

RERANK_MIN_NDCG_GAIN = 0.03
GRAPH_MIN_MULTIHOP_RECALL_GAIN = 0.05


async def _query_tags(services: Services, question: str, use_graph: bool) -> list[str]:
    tags = yake_keywords(question, top=5)
    if use_graph and services.graph is not None:
        tags += await services.graph.related_concepts(tags, limit=8)
    return tags


async def evaluate_retrieval(
    services: Services, items: list[GoldenItem], configs: list[str], k: int
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name in configs:
        cfg = CONFIGS[name]
        if cfg["graph"] and services.graph is None:
            log.warning("Skipping %s: concept graph disabled", name)
            continue
        if cfg["rerank"] and services.retriever.reranker is None:
            log.warning("Skipping %s: no reranker configured", name)
            continue
        rows = []
        for item in items:
            tags = await _query_tags(services, item.question, cfg["graph"]) if cfg["tags"] else []
            hits = await services.retriever.search(
                [item.question],
                tags=tags,
                domains=item.domains or None,
                top_k=k,
                branches=cfg["branches"],
                rerank=cfg["rerank"],
            )
            chunks = [h.chunk for h in hits]
            rel = relevance(chunks, item.expected)
            rows.append(
                {
                    "id": item.id or item.question,
                    "type": item.type,
                    "recall": recall_at_k(chunks, item.expected, k),
                    "mrr": reciprocal_rank(rel),
                    "ndcg": ndcg_at_k(rel, len(item.expected), k),
                }
            )
        report[name] = {"overall": _aggregate(rows), "by_type": _by_type(rows), "items": rows}
    return report


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0, "n": 0}
    return {m: mean(r[m] for r in rows) for m in ("recall", "mrr", "ndcg")} | {"n": len(rows)}


def _by_type(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    groups: dict[str, list] = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
    return {t: _aggregate(rs) for t, rs in groups.items()}


def ship_decisions(report: dict[str, Any]) -> list[str]:
    out = []
    if "hybrid" in report and "hybrid_rerank" in report:
        gain = report["hybrid_rerank"]["overall"]["ndcg"] - report["hybrid"]["overall"]["ndcg"]
        verdict = "keep" if gain >= RERANK_MIN_NDCG_GAIN else "drop"
        out.append(
            f"reranker: nDCG gain {gain:+.3f} (threshold {RERANK_MIN_NDCG_GAIN}) -> {verdict}"
        )
    if "hybrid_rerank" in report and "hybrid_rerank_graph" in report:
        base, graph = report["hybrid_rerank"]["by_type"], report["hybrid_rerank_graph"]["by_type"]
        if "multi_hop" in base:
            gain = graph["multi_hop"]["recall"] - base["multi_hop"]["recall"]
            lookup_ok = graph.get("lookup", {}).get("recall", 1) >= base.get("lookup", {}).get(
                "recall", 1
            )
            verdict = "ship" if gain >= GRAPH_MIN_MULTIHOP_RECALL_GAIN and lookup_ok else "hold"
            out.append(
                f"graph expansion: multi_hop recall gain {gain:+.3f}, lookup not worse: "
                f"{lookup_ok} -> {verdict}"
            )
        else:
            out.append("graph expansion: no multi_hop questions in the golden set")
    return out


async def evaluate_answers(
    services: Services, items: list[GoldenItem], settings: Settings
) -> dict[str, Any]:
    """RAGAS faithfulness and answer relevancy of `ask` answers, judged by the local model
    through Ollama's OpenAI-compatible endpoint. Needs the `eval` extra."""
    try:
        import instructor
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness
    except ImportError:
        return {"error": "install the 'eval' extra (ragas) for answer metrics"}

    client = AsyncOpenAI(api_key="ollama", base_url=f"{settings.ollama_base_url}/v1")
    # Tool-calling mode makes small local models echo the schema back; JSON mode works.
    judge = llm_factory(
        settings.chat_model, provider="openai", client=client, mode=instructor.Mode.JSON
    )
    faithfulness = Faithfulness(llm=judge)
    relevancy = AnswerRelevancy(
        llm=judge, embeddings=OpenAIEmbeddings(client=client, model=settings.embedding_model)
    )
    rows = []
    for item in items:
        payload = await services.agent.ask(item.question, domains=item.domains or None)
        contexts = [c.text for c in payload.citations]
        row: dict[str, Any] = {
            "id": item.id or item.question,
            "confidence": payload.confidence,
            "grounded": payload.trace.grounded,
        }
        try:
            if contexts:
                row["faithfulness"] = (
                    await faithfulness.ascore(
                        user_input=item.question,
                        response=payload.answer,
                        retrieved_contexts=contexts,
                    )
                ).value
            row["answer_relevancy"] = (
                await relevancy.ascore(user_input=item.question, response=payload.answer)
            ).value
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)

    def avg(key: str) -> float | None:
        vals = [r[key] for r in rows if isinstance(r.get(key), float) and not math.isnan(r[key])]
        return mean(vals) if vals else None

    return {
        "faithfulness": avg("faithfulness"),
        "answer_relevancy": avg("answer_relevancy"),
        "items": rows,
    }


def format_table(report: dict[str, Any], k: int) -> str:
    lines = [
        f"| config | recall@{k} | MRR | nDCG@{k} | n |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, data in report.items():
        o = data["overall"]
        lines.append(
            f"| {name} | {o['recall']:.3f} | {o['mrr']:.3f} | {o['ndcg']:.3f} | {o['n']} |"
        )
    return "\n".join(lines)


async def _main(args: argparse.Namespace) -> None:
    settings = get_settings()
    items = load_golden(Path(args.golden))
    services = await build_services(settings)
    try:
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = set(configs) - set(CONFIGS)
        if unknown:
            raise SystemExit(f"Unknown configs: {sorted(unknown)}; choose from {list(CONFIGS)}")
        retrieval = await evaluate_retrieval(services, items, configs, args.k)
        print(format_table(retrieval, args.k))
        for line in ship_decisions(retrieval):
            print(f"- {line}")
        result: dict[str, Any] = {"k": args.k, "retrieval": retrieval}
        if args.answers:
            result["answers"] = await evaluate_answers(services, items, settings)
            a = result["answers"]
            print(
                f"faithfulness={a.get('faithfulness')} answer_relevancy={a.get('answer_relevancy')}"
            )
        out = Path(args.out or settings.data_dir / "eval")
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"report-{datetime.now(UTC):%Y%m%dT%H%M%S}.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"report: {path}")
    finally:
        await services.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Knowledge Base retrieval and answers")
    parser.add_argument("golden", help="JSONL golden set")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--answers", action="store_true", help="also score ask() answers (RAGAS)")
    parser.add_argument("--out", default=None)
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
