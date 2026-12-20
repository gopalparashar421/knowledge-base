# knowledge-base-mcp-server

A personal knowledge base exposed as a FastMCP server. Documents (PDF, Word, PowerPoint, Excel,
Markdown, HTML) and YouTube lectures are converted to Markdown, chunked along their structure,
enriched with tags by a local Ollama model and indexed in LanceDB for hybrid dense + BM25 search.
Questions are answered by a LangGraph agent that grades, rewrites and cites its sources.

See [docs/design.md](docs/design.md) for the design and the reasoning behind it.

## Install and connect an MCP client

The server is published on PyPI, so no clone is needed. You only need
[uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) (chat and embedding models):

```bash
ollama pull qwen3:8b     # chat model (KB_CHAT_MODEL)
ollama pull bge-m3       # embedding model (KB_EMBEDDING_MODEL)
```

Add this to your client's `mcp.json` (see [examples/mcp.json](examples/mcp.json) for more variants):

```json
{
  "mcpServers": {
    "knowledge-base": {
      "command": "uvx",
      "args": ["knowledge-base-mcp-server"]
    }
  }
}
```

The first start downloads the dependencies and can take a few minutes; run
`uvx knowledge-base-mcp-server` once in a terminal to warm the cache. Add extras with
`"args": ["--from", "knowledge-base-mcp-server[rerank]", "knowledge-base-mcp-server"]`
(`rerank`, `docling`, `graph`, `eval`, or `all`).

## Where data lives

Everything is local by default and needs no extra services:

| Piece | Default | Override |
| --- | --- | --- |
| Embeddings and chat | Ollama at `http://localhost:11434` | `KB_OLLAMA_BASE_URL` |
| Vector store | LanceDB in `~/.knowledge-base-mcp-server/lancedb` | `KB_LANCEDB_PATH` (defaults to `KB_DATA_DIR/lancedb`) |
| Registry (documents, jobs, tag aliases) | SQLite in `~/.knowledge-base-mcp-server` | `KB_DATA_DIR` |

Multiple MCP server processes on the same machine can share the LanceDB directory. Reads can run
concurrently; writes are serialized with a cross-process lock. Keep the database on a local
filesystem accessible to all clients.

## Docker

```bash
docker compose up -d        # server on http://localhost:8000/mcp with persistent LanceDB storage
docker compose --profile graph up -d   # also Neo4j for the concept graph
```

Then connect with `{"url": "http://localhost:8000/mcp"}`. Put sources to ingest in `./inbox`.

## Development

```powershell
uv sync                  # add --extra rerank, --extra docling, --extra graph, --extra eval as needed
copy .env.example .env   # then adjust
uv run knowledge-base-mcp-server
```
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
