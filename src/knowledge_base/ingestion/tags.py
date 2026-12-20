"""Tag normalization into a controlled vocabulary: canonical lowercase singular forms, with
user-defined aliases (abbreviations, synonyms) mapped to their canonical form."""

import re
from collections.abc import Iterable, Mapping

_KEEP_S_ENDINGS = ("ss", "us", "is", "as", "os", "ics", "sis")
_PUNCT = re.compile(r"[^\w\s\-+.#/]")


def _singular(word: str) -> str:
    if len(word) <= 3 or word.endswith(_KEEP_S_ENDINGS) or not word.endswith("s"):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes")):
        return word[:-2]
    return word[:-1]


def normalize_tag(tag: str, aliases: Mapping[str, str] | None = None) -> str:
    aliases = aliases or {}
    text = tag.strip().lower().replace("_", " ")
    text = _PUNCT.sub(" ", text)
    text = " ".join(text.split()).strip(" .-/")
    if not text:
        return ""
    if text in aliases:
        return aliases[text]
    words = text.split()
    words[-1] = _singular(words[-1])
    text = " ".join(words)
    return aliases.get(text, text)


def canonicalize(
    tags: Iterable[str], aliases: Mapping[str, str] | None = None, limit: int = 12
) -> list[str]:
    seen: dict[str, None] = {}
    for tag in tags:
        norm = normalize_tag(tag, aliases)
        if 2 <= len(norm) <= 60 and norm not in seen:
            seen[norm] = None
    return list(seen)[:limit]


def tags_search_text(tags: Iterable[str], aliases: Mapping[str, str] | None = None) -> str:
    """Text for the tag BM25 vector: canonical tags plus every alias that maps to them, so a
    query using either form matches."""
    aliases = aliases or {}
    reverse: dict[str, list[str]] = {}
    for alias, canonical in aliases.items():
        reverse.setdefault(canonical, []).append(alias)
    parts = []
    for tag in tags:
        parts.append(tag)
        parts.extend(reverse.get(tag, []))
    return " ; ".join(parts)
