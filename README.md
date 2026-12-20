# knowledge-base-mcp-server

A personal knowledge base exposed as a FastMCP server. Documents (PDF, Word, PowerPoint, Excel,
Markdown, HTML) and YouTube lectures are converted to Markdown, chunked along their structure,
enriched with tags by a local Ollama model and indexed in Qdrant for hybrid dense + BM25 search.
Questions are answered by a LangGraph agent that grades, rewrites and cites its sources.

See [docs/design.md](docs/design.md) for the design and the reasoning behind it.

## Setup

```powershell
ollama pull qwen3:8b     # chat model (KB_CHAT_MODEL)
ollama pull bge-m3       # embedding model (KB_EMBEDDING_MODEL)
docker compose up -d qdrant
uv sync                  # add --extra rerank, --extra docling, --extra graph, --extra eval as needed
copy .env.example .env   # then adjust
```

## Connect an MCP client

```json
{
  "mcpServers": {
    "knowledge-base": {
      "command": "uv",
      "args": ["run", "--directory", "C:/path/to/knowledge-base", "knowledge-base-mcp-server"]
    }
  }
}
```

Or run everything in Docker with `KB_TRANSPORT=http`: `docker compose up -d` (add
`--profile graph` for Neo4j). The server then listens on port 8000.

## Domain-agnostic by design

Nothing is preconfigured for a particular subject. `domains` are optional labels you choose at `ingest` time and can later filter on in `search`, `ask` and `list_documents`; leaving them empty searches everything. To let the query analyzer infer domains from a question, list them in `KB_DOMAINS='["cooking", "project-x"]'`. Abbreviations and synonyms in tags are normalized through aliases you add with `add_tag_alias` (none are built in).

## Tools

| Tool | Purpose |
| --- | --- |
| `ingest` | File, folder or YouTube URL into the index (background job) |
| `ingestion_status` | Progress and result of an ingest job |
| `search` | Hybrid search returning chunks with their original text |
| `ask` | Answer from the retrieval agent, with citations and confidence |
| `get_chunk`, `get_outline` | A chunk with its neighbours; a document's section tree |
| `list_documents`, `delete_document`, `reindex` | Manage indexed documents |
| `list_tags`, `add_tag_alias` | Inspect and normalize the tag vocabulary |
| `related_concepts`, `rebuild_graph` | Concept graph (requires `KB_GRAPH_ENABLED=true`) |

## Evaluation

Copy `eval/golden.example.jsonl` to `eval/golden.jsonl`, replace it with real questions from your
corpus, then compare retrieval configurations (and optionally RAGAS answer metrics):

```powershell
uv run knowledge-base-mcp-server-eval eval/golden.jsonl --answers
```

The report recommends whether the reranker and the concept graph earn their cost.

## Tests

```powershell
uv run pytest
$env:KB_TEST_NEO4J_URI="bolt://localhost:7687"; uv run --extra graph pytest tests/test_graph_store.py
```

The Neo4j tests wipe graph nodes, so only point them at a throwaway instance.
