from typing import Literal

from pydantic import BaseModel, Field

# Fields in these schemas are deliberately required: Ollama constrains decoding to the JSON
# schema, and small models emit `{}` whenever a property is optional.


class QueryAnalysis(BaseModel):
    intent: Literal["lookup", "conceptual", "multi_hop"] = Field(
        description=(
            "lookup: a specific fact, parameter, definition or API detail. "
            "conceptual: explain or compare ideas. "
            "multi_hop: connects two or more concepts that may live in different documents."
        )
    )
    domains: list[str] = Field(description="Relevant domains from the known list, or []")
    tags: list[str] = Field(description="3-8 search keyphrases")
    rewrites: list[str] = Field(description="Up to 3 alternative phrasings of the question")


class PassageGrade(BaseModel):
    """Graded one passage per call: small models asked to list relevant passage numbers
    tend to return an empty list."""

    relevant: bool = Field(description="True if the passage helps answer the question")


class QueryRewrite(BaseModel):
    query: str = Field(description="A better search query for the same information need")


class Groundedness(BaseModel):
    grounded: bool = Field(description="True if every claim is supported by the sources")
    unsupported_claims: list[str] = Field(description="Claims not supported by the sources, or []")


ANALYZE_SYSTEM = """You analyze questions sent to a personal technical knowledge base.
Known domains: {domains}.
Classify the intent, pick only domains from the known list that clearly apply (or none), \
extract 3-8 search keyphrases (expand abbreviations), and write up to 3 alternative phrasings \
that use different vocabulary than the question."""

GRADE_SYSTEM = """You judge whether a retrieved passage helps answer a question. Answer \
relevant=true if it contains information that answers the question, even partially; false if \
it is only on a related topic."""

REWRITE_SYSTEM = """The search for this question returned few relevant passages. Write one \
different search query (at most 15 words) for the same information need: use synonyms, the \
formal name of the concept, or a more general formulation. Previous queries: {previous}"""

GENERATE_SYSTEM = """You answer questions using only the numbered sources from a personal \
knowledge base.
Rules:
- Cite every factual sentence with the source numbers in square brackets, e.g. [1] or [2][3].
- Use only information in the sources. If they do not contain the answer, say what is missing.
- Keep formulas, code and parameter names exactly as written in the sources.
- Be concise and technical."""

GENERATE_FEEDBACK = """Your previous answer contained claims not supported by the sources:
{claims}
Rewrite the answer without them, citing sources for every claim."""

GROUNDED_SYSTEM = """Check whether the answer is fully supported by the numbered sources. \
List any claims that are not supported. Citations must point to sources that contain the \
claim."""
