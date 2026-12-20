# Knowledge Base: Design Document

Status: accepted for Phase 1 implementation. Phase 2 (knowledge graph) is gated on evaluation results.

## 1. Context and goals

Day-to-day work spans several projects that draw on the same background knowledge: reference documents, API docs, web pages and many YouTube lectures. Knowledge Base is a domain-agnostic, local-first knowledge base that ingests these sources once and serves them to any MCP client (Cursor, Claude Desktop, other agents) through a FastMCP server.

Goals:

- Ingest PDF, Word, PowerPoint, HTML, Markdown and YouTube lectures into one searchable store.
- Chunk by document structure (headings, tables, code, equations) instead of fixed-size or recursive splitting, with no overlap between chunks.
- Remove noise before embedding so vectors represent content, not boilerplate.
- Retrieve with hybrid search (dense vectors + BM25 over text + BM25 over tags + metadata filters), rerank, and return verbatim source text as citations.
- Run entirely on local models through Ollama.
- Expose both a raw `search` tool (let the calling agent reason) and an `ask` tool (a LangGraph agent answers with citations).

Non-goals for Phase 1:

- A full knowledge graph with community summaries (Microsoft GraphRAG) or logical-form reasoning (KAG).
- Multi-user access control. This is a personal knowledge base.
- OCR of scanned documents beyond what Docling offers.

## 2. Choosing a retrieval paradigm

### 2.1 Options

**Hybrid RAG** (dense vectors + BM25 + metadata filters + reranker)

- Pros: cheap, incremental ingestion; precise on lookups ("what are the params of the Delta Exchange place-order endpoint?"); citations map one-to-one onto chunks; easy to evaluate and debug.
- Cons: weak on multi-hop questions ("how does Adam relate to natural gradient descent?") and on global questions ("summarize everything I have on market making"), because each chunk is scored independently.

**GraphRAG (Microsoft-style)**

- An LLM extracts entities and relations from every chunk, clusters the graph into communities (Leiden) and writes a summary per community. Queries run either locally (entity neighbourhood) or globally (map-reduce over community summaries).
- Pros: best-in-class on global, sensemaking questions; links concepts across documents.
- Cons: ingestion cost is several LLM calls per chunk, which is slow on a local 7-8B model; small models extract noisy, inconsistent entities; adding one document can change communities and force re-summarisation; answers are harder to cite back to verbatim text.

**LightRAG-style graph-augmented RAG**

- Entities and relations are extracted per chunk and stored in a graph whose nodes point back to chunk IDs. Retrieval combines low-level (entity) and high-level (theme) keywords with vector search.
- Pros: incremental updates without global re-clustering; graph is used to expand and connect, while chunks remain the unit of citation.
- Cons: still needs entity extraction at ingest; quality depends on entity normalization.

**KAG (Knowledge Augmented Generation, Ant Group / OpenSPG)**

- Builds a schema-constrained knowledge graph, mutually indexes graph nodes and text chunks, and answers by translating the question into logical forms executed over the graph plus retrieval.
- Pros: strong on professional domains with strict schemas and reasoning (legal, medical, finance compliance).
- Cons: requires designing and maintaining a domain schema, heavy framework (OpenSPG), high ingestion cost; overkill for a personal multi-domain knowledge base whose schema changes as interests change.

### 2.2 Decision: a staged hybrid

- **Phase 1: structure-aware hybrid RAG.** Markdown-structured chunks, dense + sparse + tag retrieval fused with Reciprocal Rank Fusion (RRF), a cross-encoder reranker, and corrective loops (grade, rewrite, retry; groundedness check) in LangGraph.
- **Phase 2: LightRAG-style concept graph in Neo4j.** Built from the `tags` and `entities` that Phase 1 already extracts for every chunk, so enabling it does not require re-ingesting documents. Used only for query expansion on multi-hop questions and for a `related_concepts` tool.
- **Borrowed from KAG:** mutual indexing (chunk to concept and back) and a controlled vocabulary for tags (the tag registry, section 6.3).
- **Out of scope until evaluation shows a gap:** community summaries and logical-form reasoning.

The reasoning: most day-to-day questions against this corpus are lookups and concept explanations, which hybrid RAG with good chunking answers well. Graph features cost the most at ingestion on local hardware, so they must earn their place on a measured benchmark (section 10).

## 3. Architecture

```mermaid
flowchart LR
    client[MCP client] --> server[FastMCP server]
    server --> ingestTools[Ingest tools]
    server --> queryTools[Search and ask tools]
    ingestTools --> jobs[Background job runner]
    jobs --> ingestion[Ingestion pipeline]
    ingestion --> lancedb[(LanceDB)]
    ingestion --> registry[(SQLite registry)]
    ingestion -.->|phase 2| neo4j[(Neo4j)]
    queryTools --> retrieval[LangGraph retrieval graph]
    retrieval --> lancedb
    retrieval -.->|phase 2| neo4j
    ingestion --> ollama[Ollama]
    retrieval --> ollama
```

- **FastMCP server**: tool surface for ingestion, search, answering, and administration.
- **Ingestion pipeline**: load, clean, parse structure, chunk, enrich, deduplicate, embed, upsert.
- **LanceDB**: stores dense vectors, chunk metadata, and full-text search fields in the local
  `lancedb/` directory. A cross-process lock serializes writes from multiple MCP instances.
- **SQLite registry**: documents, ingestion jobs, and the tag vocabulary. Makes ingestion idempotent.
- **Ollama**: chat model (enrichment, query analysis, grading, generation) and embedding model.
- **Cross-encoder reranker**: runs in-process with `sentence-transformers`, since Ollama does not serve cross-encoders.

## 4. Ingestion pipeline

```mermaid
flowchart LR
    src[Source] --> route{Format}
    route -->|"docx, pptx, html, md"| mid[MarkItDown]
    route -->|pdf| pdf["pymupdf4llm page_chunks, Docling fallback"]
    route -->|youtube| yt["youtube-transcript-api segments + chapters"]
    mid --> clean[Clean and normalize]
    pdf --> clean
    yt --> clean
    clean --> ast[Markdown AST section tree]
    ast --> chunk[Structure-aware chunker]
    chunk --> enrich["Ollama enrichment: tags, entities, summary"]
    enrich --> dedup[Dedup by hash and MinHash]
    dedup --> embed["Dense via Ollama"]
    embed --> lancedb[(LanceDB)]
    enrich -.->|phase 2| neo[(Neo4j)]
```

### 4.1 Loaders

Every loader returns a `LoadedDocument`: the document title, format, source URI, and an ordered list of `Page`s. A page holds markdown text plus its page number (PDF) or time range (YouTube). Keeping pages separate until chunking is what lets every chunk carry `page_start`/`page_end` or `time_start_s`/`time_end_s`.

| Format | Converter | Structure source |
| --- | --- | --- |
| docx, pptx, xlsx, html, md | MarkItDown (`markitdown[docx,pptx,pdf,youtube-transcription]`) | Native headings; pptx slides become pages |
| pdf | `pymupdf4llm.to_markdown(page_chunks=True)` | Headings rebuilt from font sizes; one page per entry |
| pdf (scanned or table-heavy) | Docling (optional extra) | Layout model, OCR, table structure |
| YouTube | `youtube-transcript-api` + page metadata | Chapters parsed from the description become `##` headings |

Notes:

- MarkItDown converts but never chunks. Its PDF converter (pdfminer/pdfplumber) yields plain text without headings or page markers, which is why PDFs go through pymupdf4llm instead.
- The Word extra is `docx`; there is no `word` extra.
- MarkItDown's YouTube converter returns the transcript without timestamps. Calling `youtube-transcript-api` directly keeps per-segment start times, which become clickable `&t=<seconds>s` citation links.
- pymupdf4llm is AGPL-licensed. Acceptable for personal use; swap to Docling (MIT) if the project is ever distributed.

### 4.2 Noise reduction (before anything is embedded)

The core rule is that every chunk stores two texts:

- `text`: the original markdown for that span, shown verbatim as a citation.
- `embed_text`: cleaned text plus a contextual breadcrumb, used for dense and BM25 vectors.

All noise removal applies to `embed_text` only, so citations stay faithful to the source while vectors represent content.

Document-level cleanup (runs on pages before parsing):

1. **Running headers and footers**: a normalized line (digits replaced by `#`) that appears on more than 50% of pages, in the first or last 3 lines of the page, is removed. Requires at least 4 pages.
2. **Page-number lines**: lines that are only `12`, `- 12 -`, `Page 12 of 40`, and similar.
3. **Table of contents pages**: a page where more than 60% of non-empty lines end in a page number pattern (`.... 12`) or are markdown links to anchors.
4. **Back matter**: sections titled References, Bibliography, Works Cited, Index, Acknowledgements are kept but chunked as `type=reference` and excluded from default search.
5. **Copyright and licence blocks** matched by a small pattern list.

Text normalization (per chunk):

1. Unicode NFKC, which also expands ligatures (`ﬁ` to `fi`).
2. Rejoin words hyphenated across line breaks (`optimi-\nzation` to `optimization`).
3. Strip base64 data URIs, empty links, image placeholders without alt text, HTML comments.
4. Collapse runs of whitespace and blank lines.
5. Code blocks and LaTeX (`$...$`, `$$...$$`) are left untouched.

Transcript cleanup:

1. Drop bracketed non-speech tags (`[Music]`, `[Applause]`, `[Laughter]`).
2. Drop filler words (`um`, `uh`, `erm`, `you know`, `I mean` at clause start) and stutter repeats (`the the`).
3. Merge segments that repeat the previous segment's tail (a common auto-caption artefact).
4. Optional: restore punctuation and sentence boundaries with Ollama for auto-generated captions, in windows of about 300 words. Without punctuation, sentence splitting, BM25 tokenization and embeddings all degrade.

Quality filters (after chunking):

1. Drop chunks whose cleaned text has fewer than 20 tokens, unless the chunk is a table, code block or image caption.
2. Drop chunks whose alphabetic-character ratio is below 0.5 (OCR garbage, number dumps), unless table or code.
3. Exact deduplication by sha256 of the normalized `embed_text` body, across the whole knowledge base.
4. Near-deduplication by MinHash (128 permutations, word 5-shingles, Jaccard above 0.9) within the current document and against existing chunks in the same domain. Catches repeated API pages and re-uploaded lectures.

### 4.3 Structure-aware chunking

Markdown is parsed with `markdown-it-py` into a flat token stream, then folded into a section tree:

```
Document
  Section (h1)
    blocks: paragraph | list | table | code | math | image
    Section (h2)
      blocks ...
```

Rules:

1. **Atomic blocks never split**: tables, fenced code, display math, and lists. A single atomic block larger than `max_tokens` becomes its own chunk (tables are additionally summarized, see 4.4).
2. **Leaf sections** whose body fits `[min_tokens, max_tokens]` (default 50 to 450) become one chunk. The minimum started at 80, but API reference pages have many complete headed sections of 60-80 tokens (one endpoint, one auth rule); merging those loses the specific heading from the breadcrumb, so only genuine fragments below 50 are merged.
3. **Oversized sections** are packed paragraph by paragraph up to `max_tokens`. If a single paragraph is still too large, it is split at semantic breakpoints: sentences are embedded with the Ollama embedding model and a break is placed where the cosine distance between adjacent sentences exceeds the 90th percentile (the LangChain `SemanticChunker` approach). Without an embedding model, the splitter falls back to sentence packing.
4. **Undersized sections** are merged into the next sibling under the same parent; a trailing undersized section merges into the previous one. Merged chunks keep the common parent's section path.
5. **No overlap.** Instead, chunks record `parent_id`, `prev_id` and `next_id`, so retrieval can expand to neighbours on demand (small-to-big) without duplicating content in the index.
6. **Contextual header**: `embed_text = "{document_title} > {section_path joined by ' > '}\n\n{cleaned body}"`. This disambiguates short chunks ("Parameters" under "Place Order" versus under "Cancel Order") at negligible cost.
7. **Page and time ranges** are tracked per block, so each chunk carries the first and last page (or time) it spans.
8. **Chunk types**: `section` for an h1/h2 section body, `subsection` for h3 and deeper, `table`, `code`, `image`, `transcript` for YouTube, `reference` for back matter.
9. **Transcripts**: with chapters, each chapter is a section and is packed as above. Without chapters, segments are packed into 60 to 180 second windows, breaking at the largest semantic distance within the window when embeddings are available.

Token counts use a fast approximation (words times 1.3) by default, so chunking does not depend on a model-specific tokenizer.

### 4.4 Enrichment with Ollama

For each chunk, one structured-output call (`ChatOllama.with_structured_output(ChunkEnrichment)`) returns:

- `tags`: 5 to 10 keyphrases a person would search for.
- `entities`: named concepts, algorithms, APIs, people, instruments (Phase 2 graph nodes).
- `summary`: one sentence. Used as the embedding body for tables and images, and shown in search results.

If the LLM is unavailable or returns invalid output, YAKE keyphrase extraction produces the tags and the summary is left empty. Enrichment is idempotent per `content_hash` and cached in SQLite so re-ingestion does not repeat LLM calls.

Tables embed `summary + header row`; the full markdown table stays in `text`. Images are captioned with a vision model (for example `qwen2.5vl`) only when `KB_CAPTION_IMAGES=true`.

## 5. Metadata schema

```python
class ChunkType(StrEnum):
    SECTION = "section"; SUBSECTION = "subsection"; TABLE = "table"
    IMAGE = "image"; CODE = "code"; TRANSCRIPT = "transcript"; REFERENCE = "reference"

class Chunk(BaseModel):
    chunk_id: str                 # uuid5 over doc_id + section_path + ordinal
    doc_id: str                   # uuid5 over the normalized source URI
    parent_id: str | None; prev_id: str | None; next_id: str | None
    document_name: str
    document_format: Literal["pdf", "docx", "pptx", "xlsx", "html", "md", "youtube", "txt"]
    source_uri: str               # file path or URL
    title: str                    # nearest heading
    section_path: list[str]       # breadcrumb of headings
    heading_level: int
    ordinal: int                  # position within the document
    type: ChunkType
    text: str                     # original, shown as citation
    embed_text: str               # cleaned + contextual header
    summary: str | None
    tags: list[str]               # normalized keyphrases (controlled vocab)
    entities: list[str]           # phase-2 graph nodes
    domains: list[str]            # optional user-defined topic labels, e.g. cooking, project-x
    page_start: int | None; page_end: int | None
    time_start_s: float | None; time_end_s: float | None
    token_count: int
    content_hash: str
    embedding_model: str
    ingested_at: datetime; source_modified_at: datetime | None
```

Chunk and document IDs are deterministic UUIDs, so re-ingesting a source produces the same IDs and
LanceDB merge-upserts overwrite rather than duplicate.

## 6. Storage

### 6.1 LanceDB table `kb_chunks`

The table stores each chunk's serialized payload, metadata columns for filtering, two indexed text
fields, and a fixed-size dense vector:

- `vector`: Ollama embeddings of `embed_text` (default `bge-m3`, 1024 dimensions; `nomic-embed-text` also works). Cosine distance.
- `fts_text`: title and chunk text, ranked with LanceDB's BM25 full-text search.
- `fts_tags`: normalized tags and aliases, ranked independently with BM25.

`doc_id`, `domains`, `type`, and `document_format` are retained as metadata columns. Dense and text
search branches are fused with reciprocal-rank fusion, with optional metadata filters and result
limits.

`KB_LANCEDB_PATH` can override the default `KB_DATA_DIR/lancedb` location. LanceDB supports
concurrent readers; a `filelock` lock in the database directory serializes table creation, upserts,
document replacement, and deletion across processes.

### 6.2 SQLite registry

- `documents`: `doc_id`, `source_uri`, `document_name`, `document_format`, `content_hash`, `domains`, `status`, `chunk_count`, timestamps, `error`.
- `jobs`: `job_id`, `source`, `status`, `progress`, `message`, `doc_ids`, timestamps.
- `enrichment_cache`: `content_hash` to enrichment JSON.
- `tags`: canonical tag, domain, count. `tag_aliases`: alias to canonical.

Re-ingesting an unchanged source (same `content_hash`) is a no-op. A changed source merge-upserts
its replacement chunks and removes stale chunk IDs while holding the cross-process write lock.

### 6.3 Tag normalization

1. Lowercase, strip punctuation, collapse whitespace, simple singularization (`networks` to `network`).
2. Alias lookup: a user-managed alias table maps abbreviations and synonyms to canonical forms (for example `sgd` to `stochastic gradient descent`). It starts empty; add entries with the `add_tag_alias` tool.
3. Both the canonical tag and its known aliases are written into the `fts_tags` field at ingestion,
   so a query using either form matches.

### 6.4 Neo4j (Phase 2)

```
(:Document {doc_id})-[:HAS_CHUNK]->(:Chunk {chunk_id})-[:MENTIONS]->(:Concept {name})
(:Concept)-[:RELATED_TO {weight}]->(:Concept)    // co-occurrence within chunks
(:Concept)-[:ALIAS_OF]->(:Concept)
```

`RELATED_TO` weights are co-occurrence counts. The graph is populated from chunk `tags` and `entities`, and can be rebuilt at any time from
LanceDB payloads without calling the LLM again.

## 7. Retrieval graph (LangGraph)

```mermaid
flowchart TD
    q[Query] --> analyze["analyze_query: intent, domains, tags, rewrites"]
    analyze --> routeNode{Intent}
    routeNode -->|lookup| hyb[Hybrid search]
    routeNode -->|conceptual| multi["Multi-query + hybrid"]
    routeNode -->|multi_hop| gexp["Concept expansion, phase 2"]
    gexp --> hyb
    multi --> fuse[RRF fuse]
    hyb --> fuse
    fuse --> rerank["Cross-encoder rerank: bge-reranker-v2-m3"]
    rerank --> grade[Grade relevance]
    grade -->|"insufficient, retries under 2"| rewrite[Rewrite query]
    rewrite --> hyb
    grade -->|ok| expand["Small-to-big: parent and sibling expansion"]
    expand --> gen[Generate with inline citations]
    gen --> check[Groundedness check]
    check -->|fail| gen
    check -->|pass| out[Answer + citations]
```

Nodes:

1. **analyze_query**: structured output with `intent` (`lookup`, `conceptual`, `multi_hop`), inferred `domains` (only from the optional `KB_DOMAINS` list; none are inferred when it is empty), candidate `tags`, and up to 3 `rewrites`. Explicit domain filters from the caller override inferred ones.
2. **search**: hybrid LanceDB query per query variant (original plus rewrites for `conceptual`). For `multi_hop`, Phase 2 adds concepts related to the query tags, which are appended to the tag query.
3. **fuse**: RRF across variants (`score = sum 1 / (60 + rank)`), deduplicated by `chunk_id`.
4. **rerank**: cross-encoder `BAAI/bge-reranker-v2-m3` over `(query, embed_text)`, keeping `top_k`. Fallback when `sentence-transformers` is not installed: keep fused order.
5. **grade**: the LLM labels each of the top chunks relevant or not. If fewer than `min_relevant` (default 2) are relevant and retries remain (max 2), **rewrite** the query and search again.
6. **expand**: for the top chunks, fetch `parent` and `prev`/`next` neighbours to give the generator surrounding context. Expanded context is for generation only; citations always point at the retrieved chunks.
7. **generate**: answer using only the numbered context, citing `[n]`. If the context is insufficient, say so.
8. **check_groundedness**: the LLM verifies every claim is supported by the cited context. One regeneration is allowed, with the failing claims fed back.

The answer payload:

```json
{
  "answer": "... [1] ... [2]",
  "citations": [
    {"n": 1, "chunk_id": "...", "document_name": "...", "section_path": ["..."],
     "page_start": 12, "page_end": 13, "time_start_s": null, "url": "...", "text": "verbatim"}
  ],
  "confidence": "high | medium | low",
  "trace": {"intent": "lookup", "queries": ["..."], "retries": 0, "grounded": true}
}
```

## 8. MCP tools (FastMCP)

| Tool | Purpose |
| --- | --- |
| `ingest(source, domains, tags=None)` | File, directory, or URL. Starts a background job and returns `job_id`. |
| `ingestion_status(job_id)` | Progress and per-document results. |
| `search(query, domains=None, types=None, top_k=10)` | Reranked chunks with citation data, no generation. |
| `ask(question, domains=None, top_k=8)` | Runs the LangGraph agent; returns the answer payload above. |
| `get_chunk(chunk_id, expand="none", "parent", "siblings")` | Fetch a chunk and optionally its neighbours. |
| `get_outline(doc_id)` | Section tree of a document with chunk IDs. |
| `list_documents(domain=None)` | Registry listing. |
| `delete_document(doc_id)` / `reindex(doc_id)` | Administration. |
| `list_tags(domain=None, limit=100)` | Tag vocabulary with counts. |
| `related_concepts(term, limit=10)` | Phase 2 only. |

`search` is the recommended tool when the calling agent is a stronger model than the local Ollama model: it returns evidence and lets the caller reason. `ask` is for when a self-contained answer is wanted.

Ingestion is long-running, so `ingest` returns immediately and work happens in a background task; the job record is the source of truth for progress.

## 9. Models (defaults, all configurable)

| Role | Default | Notes |
| --- | --- | --- |
| Chat (enrichment, analysis, grading, answers) | `qwen3:8b` | Needs reliable JSON/tool output |
| Embeddings | `bge-m3` | Multilingual, 1024 dimensions, 8k context |
| Reranker | `BAAI/bge-reranker-v2-m3` | Local via `sentence-transformers` (optional extra) |
| Vision captions | `qwen2.5vl:7b` | Off by default |
| Lexical search | LanceDB full-text search | BM25 indexes over chunk text and tags |

Changing the embedding model requires re-indexing; the model name is stored on every chunk.

## 10. Evaluation gate

- A golden set per domain (target about 50 questions each), stored as JSONL: `question`, `domains`, `expected_chunk_ids` or `expected_doc_ids`, `type` (`lookup`, `conceptual`, `multi_hop`).
- Retrieval metrics: recall@k, MRR, nDCG@k.
- Answer metrics (optional, via RAGAS with an Ollama judge): faithfulness, answer relevance.
- Ablations, each a retrieval configuration run over the same golden set:
  1. dense only
  2. dense + BM25 text
  3. dense + BM25 text + BM25 tags
  4. (3) + reranker
  5. (4) + graph concept expansion (Phase 2)
- Ship criteria: the reranker stays if it improves nDCG@10 by at least 3 points; graph expansion ships if it improves recall@10 on `multi_hop` questions by at least 5 points without lowering `lookup` recall.

## 11. Phases

1. Design document (this file).
2. Scaffold: dependencies, configuration, Docker Compose with embedded LanceDB, Dockerfile on `uv`.
3. Ingestion: loaders, cleaning, chunking, enrichment, deduplication, tag registry.
4. Storage: LanceDB table and SQLite registry.
5. Retrieval: LangGraph graph.
6. MCP server.
7. Evaluation harness.
8. Phase 2: Neo4j concept graph, behind `KB_GRAPH_ENABLED`.

## 12. Risks

- **Python 3.14 wheels**: pymupdf and torch (Docling, reranker) may lag new Python releases. Heavy, optional components live in extras so the core installs regardless.
- **Local model quality**: small models can produce invalid structured output. Every LLM step has a deterministic fallback (YAKE tags, fused order without grading, answer without groundedness check) and the trace reports which fallbacks fired.
- **YouTube transcript availability**: some videos have no transcript or block automated access. The job records the failure per source; audio transcription is a future option.
- **Embedding model changes** require a full re-index; the collection records the model and dimension and refuses mismatched writes.
