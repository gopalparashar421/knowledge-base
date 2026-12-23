from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from knowledge_base_mcp_server.models import Chunk


class ExpectedRef(BaseModel):
    """Identifies a passage that should be retrieved. Matching by document and section (or a
    text snippet) survives re-chunking, unlike raw chunk ids."""

    chunk_id: str | None = None
    doc: str | None = Field(default=None, description="document_name or doc_id")
    section: str | None = Field(default=None, description="substring of the section path")
    contains: str | None = Field(default=None, description="substring of the chunk text")

    @model_validator(mode="after")
    def _not_empty(self) -> ExpectedRef:
        if not any([self.chunk_id, self.doc, self.section, self.contains]):
            raise ValueError("an expected reference needs at least one field")
        return self

    def matches(self, chunk: Chunk) -> bool:
        if self.chunk_id and chunk.chunk_id != self.chunk_id:
            return False
        if self.doc and self.doc not in (chunk.document_name, chunk.doc_id):
            return False
        if self.section and self.section.lower() not in " > ".join(chunk.section_path).lower():
            return False
        if self.contains and self.contains.lower() not in chunk.text.lower():
            return False
        return True


class GoldenItem(BaseModel):
    id: str | None = None
    question: str
    domains: list[str] = Field(default_factory=list)
    type: Literal["lookup", "conceptual", "multi_hop"] = "lookup"
    expected: list[ExpectedRef]


def load_golden(path: Path) -> list[GoldenItem]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("//"):
            items.append(GoldenItem.model_validate(json.loads(line)))
    return items


def relevance(chunks: Sequence[Chunk], expected: Sequence[ExpectedRef]) -> list[bool]:
    return [any(ref.matches(c) for ref in expected) for c in chunks]


def recall_at_k(chunks: Sequence[Chunk], expected: Sequence[ExpectedRef], k: int) -> float:
    top = chunks[:k]
    found = sum(1 for ref in expected if any(ref.matches(c) for c in top))
    return found / len(expected) if expected else 0.0


def reciprocal_rank(rel: Sequence[bool]) -> float:
    for i, r in enumerate(rel):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(rel: Sequence[bool], n_expected: int, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel[:k]) if r)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_expected, k)))
    return dcg / ideal if ideal else 0.0
