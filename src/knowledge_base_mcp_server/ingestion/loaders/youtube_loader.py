import html
import json
import logging
import re
from urllib.parse import parse_qs, urlparse

import httpx

from knowledge_base_mcp_server.models import Chapter, LoadedDocument, TranscriptSegment

log = logging.getLogger(__name__)

_CHAPTER_LINE = re.compile(
    r"^\s*[\(\[]?((?:\d{1,2}:)?\d{1,2}:\d{2})[\)\]]?\s*(?:[-–—:|]\s*)?(.+?)\s*$"
)
_PREFERRED_LANGUAGES = ("en", "en-US", "en-GB")


def is_youtube_url(source: str) -> bool:
    host = urlparse(source).netloc.lower()
    return host.endswith(("youtube.com", "youtu.be"))


def video_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.netloc.lower().endswith("youtu.be"):
        return parsed.path.lstrip("/").split("/")[0]
    if parsed.path.startswith(("/embed/", "/shorts/", "/live/")):
        return parsed.path.split("/")[2]
    ids = parse_qs(parsed.query).get("v")
    if not ids:
        raise ValueError(f"Cannot find a video id in {url}")
    return ids[0]


def _to_seconds(stamp: str) -> float:
    total = 0
    for part in stamp.split(":"):
        total = total * 60 + int(part)
    return float(total)


def parse_chapters(description: str) -> list[Chapter]:
    """YouTube chapters are description lines starting with a timestamp; the first must be 0:00."""
    chapters = []
    for line in description.splitlines():
        m = _CHAPTER_LINE.match(line)
        if m:
            chapters.append(Chapter(start=_to_seconds(m.group(1)), title=m.group(2).strip()))
    if len(chapters) < 2 or chapters[0].start != 0:
        return []
    return sorted(chapters, key=lambda c: c.start)


def _fetch_metadata(video_id: str) -> tuple[str, str]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        resp = httpx.get(
            url,
            headers={"Accept-Language": "en-US,en;q=0.9", "User-Agent": "Mozilla/5.0"},
            follow_redirects=True,
            timeout=20,
        )
        resp.raise_for_status()
    except httpx.HTTPError:
        log.warning("Could not fetch YouTube page for %s", video_id)
        return "", ""
    page = resp.text
    title = ""
    m = re.search(r'<meta\s+name="title"\s+content="([^"]*)"', page) or re.search(
        r'<meta\s+property="og:title"\s+content="([^"]*)"', page
    )
    if m:
        title = html.unescape(m.group(1))
    description = ""
    m = re.search(r'"shortDescription":("(?:[^"\\]|\\.)*")', page)
    if m:
        description = json.loads(m.group(1))
    return title, description


def _fetch_transcript(video_id: str) -> list[TranscriptSegment]:
    from youtube_transcript_api import NoTranscriptFound, YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    try:
        fetched = api.fetch(video_id, languages=_PREFERRED_LANGUAGES)
    except NoTranscriptFound:
        transcript = next(iter(api.list(video_id)))
        if transcript.is_translatable and transcript.language_code not in _PREFERRED_LANGUAGES:
            transcript = transcript.translate("en")
        fetched = transcript.fetch()
    return [
        TranscriptSegment(start=s.start, end=s.start + s.duration, text=s.text)
        for s in fetched
        if s.text.strip()
    ]


def load_youtube(url: str) -> LoadedDocument:
    video_id = video_id_from_url(url)
    title, description = _fetch_metadata(video_id)
    segments = _fetch_transcript(video_id)
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    return LoadedDocument(
        source_uri=canonical,
        document_name=title or video_id,
        document_format="youtube",
        title=title or video_id,
        segments=segments,
        chapters=parse_chapters(description),
        converter="youtube-transcript-api",
    )
