import pytest
from fakes import FakeLLM
from fastmcp import Client
from fastmcp.exceptions import ToolError

from knowledge_base_mcp_server.config import Settings
from knowledge_base_mcp_server.jobs import JobRunner
from knowledge_base_mcp_server.retrieval import prompts as P
from knowledge_base_mcp_server.retrieval.graph import RetrievalAgent
from knowledge_base_mcp_server.retrieval.retriever import HybridRetriever
from knowledge_base_mcp_server.server import create_server
from knowledge_base_mcp_server.services import Services


def _llm():
    return FakeLLM(
        structured={
            P.QueryAnalysis: lambda p: P.QueryAnalysis(
                intent="lookup", domains=[], tags=["hessian"], rewrites=[]
            ),
            P.PassageGrade: lambda p: P.PassageGrade(relevant=True),
            P.Groundedness: lambda p: P.Groundedness(grounded=True, unsupported_claims=[]),
        },
        text_handler=lambda p: "Newton's method uses the Hessian to rescale the gradient [1].",
    )


@pytest.fixture
def server(registry, store, embeddings, sparse, pipeline):
    retriever = HybridRetriever(store, embeddings, sparse, aliases=registry.aliases)
    services = Services(
        settings=Settings(),
        registry=registry,
        qdrant=store.client,
        store=store,
        pipeline=pipeline,
        retriever=retriever,
        agent=RetrievalAgent(_llm(), retriever, ["optimization"]),
        jobs=JobRunner(registry, pipeline),
    )

    async def factory(settings):
        return services

    return create_server(factory), services


def _data(result):
    content = result.structured_content
    return content.get("result", content) if isinstance(content, dict) else content


async def test_end_to_end_tools(tmp_path, server):
    mcp, services = server
    docs = tmp_path / "inbox"
    docs.mkdir()
    (docs / "newton.md").write_text(
        "# Second Order Methods\n\n## Newton's Method\n\n"
        + "Newton's method rescales the gradient by the inverse Hessian, giving quadratic "
        "convergence near a minimum when the Hessian is positive definite. "
        * 3
        + "\n\n## Quasi-Newton\n\n"
        + "BFGS and L-BFGS approximate the inverse Hessian from successive gradient differences "
        "so each step costs far less than forming the full Hessian matrix. " * 3,
        encoding="utf-8",
    )

    async with Client(mcp) as client:
        tools = {t.name for t in await client.list_tools()}
        assert {"ingest", "search", "ask", "get_outline", "related_concepts"} <= tools

        job = _data(
            await client.call_tool("ingest", {"source": str(docs), "domains": ["Optimization"]})
        )
        assert job["sources"] == 1
        await services.jobs.wait()
        status = _data(await client.call_tool("ingestion_status", {"job_id": job["job_id"]}))
        assert status["status"] == "completed", status
        assert status["results"][0]["chunks"] == 2

        found = _data(
            await client.call_tool("search", {"query": "L-BFGS inverse Hessian", "top_k": 2})
        )
        top = found["results"][0]
        assert top["section_path"][-1] == "Quasi-Newton"
        assert "L-BFGS" in top["text"]

        answer = _data(
            await client.call_tool("ask", {"question": "What does Newton's method use?"})
        )
        assert answer["citations"] and answer["confidence"] == "high"

        chunk = _data(
            await client.call_tool("get_chunk", {"chunk_id": top["chunk_id"], "expand": "siblings"})
        )
        assert chunk["neighbours"]["prev"] is not None

        doc_id = top["doc_id"]
        tree = _data(await client.call_tool("get_outline", {"doc_id": doc_id}))
        assert [s["title"] for s in tree["sections"][0]["sections"]] == [
            "Newton's Method",
            "Quasi-Newton",
        ]

        documents = _data(await client.call_tool("list_documents", {"domain": "optimization"}))
        assert documents[0]["doc_id"] == doc_id

        alias = _data(
            await client.call_tool("add_tag_alias", {"alias": "BFGS", "canonical": "quasi-newton"})
        )
        assert alias == {"alias": "bfgs", "canonical": "quasi-newton"}

        reindex = _data(await client.call_tool("reindex", {"doc_id": doc_id}))
        await services.jobs.wait()
        again = _data(await client.call_tool("ingestion_status", {"job_id": reindex["job_id"]}))
        assert again["results"][0]["status"] == "indexed"

        with pytest.raises(ToolError, match="disabled"):
            await client.call_tool("related_concepts", {"term": "hessian"})

        await client.call_tool("delete_document", {"doc_id": doc_id})
        assert _data(await client.call_tool("list_documents", {})) == []
        with pytest.raises(ToolError, match="No supported files"):
            await client.call_tool("ingest", {"source": str(tmp_path / "empty"), "domains": []})
