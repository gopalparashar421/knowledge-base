"""Noise reduction. Document-level rules run on pages before parsing; text rules run only on the
text that gets embedded, never on the text stored for citations."""

import re
import unicodedata
from collections import Counter

from knowledge_base_mcp_server.models import Page, TranscriptSegment

_EDGE_LINES = 3
_REPEAT_FRACTION = 0.5
_MIN_PAGES_FOR_REPEATS = 4

_PAGE_NUMBER_LINE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?(?:\s*[-–—])?\s*$",
    re.IGNORECASE,
)
_TOC_LINE = re.compile(r"(?:\.{3,}|…+|\s{3,})\s*\d{1,4}\s*$|^\s*[-*]?\s*\[[^\]]+\]\(#[^)]*\)\s*$")
_COPYRIGHT = re.compile(
    r"^\s*(?:©|\(c\)|copyright\b|all rights reserved|licensed under\b).*$",
    re.IGNORECASE | re.MULTILINE,
)
BACK_MATTER_TITLES = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(references|bibliography|works cited|index|acknowledge?ments?"
    r"|further reading|citations)\s*$",
    re.IGNORECASE,
)

_FENCE = re.compile(r"(^```.*?^```[ \t]*$|^~~~.*?^~~~[ \t]*$)", re.MULTILINE | re.DOTALL)
_DISPLAY_MATH = re.compile(r"(\$\$.*?\$\$)", re.DOTALL)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_DATA_URI_IMAGE = re.compile(r"!\[([^\]]*)\]\(data:[^)]*\)")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"(?<!!)\[([^\]]*)\]\([^)]*\)")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_EMPHASIS = re.compile(r"(\*\*|__|(?<![\w*])\*(?!\s)|(?<![\w_])_(?!\s))")
_HEADING_MARK = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$", re.MULTILINE)
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE = re.compile(r"\n{3,}")

_NON_SPEECH = re.compile(r"\[(?:music|applause|laughter|inaudible|silence|noise|cheering)\]", re.I)
_FILLERS = re.compile(r"\b(?:um+|uh+|erm+|hmm+|uh-huh)\b[,.]?\s*", re.IGNORECASE)
_CLAUSE_FILLERS = re.compile(r"(^|[.?!,]\s+)(?:you know|i mean),?\s+", re.IGNORECASE)
_STUTTER = re.compile(r"\b(\w+)(\s+\1\b)+", re.IGNORECASE)


def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_edge_lines(pages: list[Page]) -> list[Page]:
    """Drop running headers/footers: lines near the top or bottom of a page that repeat on
    more than half the pages (digits normalized so "Page 3" and "Page 4" match)."""
    if len(pages) < _MIN_PAGES_FOR_REPEATS:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        lines = [ln for ln in page.markdown.splitlines() if ln.strip()]
        edges = {_line_key(ln) for ln in lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]}
        counts.update(edges)
    threshold = len(pages) * _REPEAT_FRACTION
    repeated = {key for key, n in counts.items() if n > threshold and key}
    if not repeated:
        return pages
    cleaned = []
    for page in pages:
        lines = page.markdown.splitlines()
        non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
        edge_idx = set(non_empty[:_EDGE_LINES] + non_empty[-_EDGE_LINES:])
        kept = [
            ln for i, ln in enumerate(lines) if not (i in edge_idx and _line_key(ln) in repeated)
        ]
        cleaned.append(page.model_copy(update={"markdown": "\n".join(kept)}))
    return cleaned


def is_toc_page(markdown: str) -> bool:
    lines = [ln for ln in markdown.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 5:
        return False
    hits = sum(1 for ln in lines if _TOC_LINE.search(ln))
    return hits / len(lines) > 0.6


def remove_page_number_lines(markdown: str) -> str:
    return "\n".join(ln for ln in markdown.splitlines() if not _PAGE_NUMBER_LINE.match(ln))


def clean_pages(pages: list[Page]) -> list[Page]:
    pages = remove_repeated_edge_lines(pages)
    out = []
    for page in pages:
        if is_toc_page(page.markdown):
            continue
        md = remove_page_number_lines(page.markdown)
        md = _COPYRIGHT.sub("", md)
        out.append(page.model_copy(update={"markdown": md}))
    return out


def _protect(text: str, patterns: list[re.Pattern[str]]) -> tuple[str, list[str]]:
    saved: list[str] = []

    def stash(m: re.Match[str]) -> str:
        saved.append(m.group(0))
        return f"\x00{len(saved) - 1}\x00"

    for pattern in patterns:
        text = pattern.sub(stash, text)
    return text, saved


def _restore(text: str, saved: list[str]) -> str:
    return re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m.group(1))], text)


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")


def to_embed_body(markdown: str) -> str:
    """Markdown to the plain-ish text that is embedded: keeps words, code and math; drops
    markup, URLs, data URIs, HTML and layout characters."""
    text = normalize_unicode(markdown)
    text, saved = _protect(text, [_FENCE, _DISPLAY_MATH])
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _HTML_COMMENT.sub("", text)
    text = _DATA_URI_IMAGE.sub(r"\1", text)
    text = _IMAGE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _HTML_TAG.sub(" ", text)
    text = _HEADING_MARK.sub("", text)
    text = _TABLE_RULE.sub("", text)
    text = _EMPHASIS.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(ln.strip() for ln in text.splitlines())
    text = _MULTI_NEWLINE.sub("\n\n", text).strip()
    return _restore(text, saved)


def clean_transcript_text(text: str) -> str:
    text = normalize_unicode(text).replace("\n", " ")
    text = _NON_SPEECH.sub(" ", text)
    text = _FILLERS.sub("", text)
    text = _CLAUSE_FILLERS.sub(r"\1", text)
    text = _STUTTER.sub(r"\1", text)
    return _MULTI_SPACE.sub(" ", text).strip()


def merge_overlapping_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Auto-captions often repeat the tail of the previous line at the start of the next."""
    out: list[TranscriptSegment] = []
    for seg in segments:
        text = seg.text.strip()
        if out:
            prev_words = out[-1].text.split()
            words = text.split()
            for k in range(min(len(prev_words), len(words)), 0, -1):
                if [w.lower() for w in prev_words[-k:]] == [w.lower() for w in words[:k]]:
                    words = words[k:]
                    break
            text = " ".join(words)
        if text:
            out.append(seg.model_copy(update={"text": text}))
    return out


def clean_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    merged = merge_overlapping_segments(segments)
    cleaned = []
    for seg in merged:
        text = clean_transcript_text(seg.text)
        if text:
            cleaned.append(seg.model_copy(update={"text": text}))
    return cleaned


def alpha_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isalpha() for c in chars) / len(chars)


def estimate_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3 + 0.5)


def is_back_matter(title: str) -> bool:
    return bool(BACK_MATTER_TITLES.match(title))
