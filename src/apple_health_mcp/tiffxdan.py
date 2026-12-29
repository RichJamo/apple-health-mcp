"""Which YouTube video a Tiff x Dan workout page is: read from the page itself.

A Tiff x Dan workout link (``https://tiffxdan.com/workouts/<name>``) names no video in
its URL, but the page carries structured data for search engines (schema.org JSON-LD)
with a ``VideoObject`` whose ``embedUrl`` is the workout's YouTube video. This module
fetches the page and reads that id; ``youtube.py`` then looks the video up as for any
YouTube link.

Seen on the real pages, 2026-12-29: a top-level JSON-LD list holding a
``VideoObject`` (with ``embedUrl`` ``https://www.youtube.com/embed/<id>``) and a
``BreadcrumbList``; pages of about 90 KB; robots.txt ``User-agent: * / Allow: /``.
The parser also finds a ``VideoObject`` nested deeper, in case the layout changes.

**A second call out.** It sends tiffxdan.com a plain request for that one public page,
following the site's redirects: the page's link, as logged, and nothing else (no
key, no health data).

Public API:
- ``is_workout_page(url)``                -> whether ``url`` is a Tiff x Dan workout page
- ``fetch_page_video_id(url, *, ...)``    -> the YouTube id the page names, or
  ``youtube.VideoLookupError`` in fixed words
"""

from __future__ import annotations

import json
import re
from http.client import HTTPException
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from apple_health_mcp.youtube import VideoLookupError, video_id_from_url

PAGE_TIMEOUT_SECONDS = 5.0
# A workout page is about 90 KB; reading stops here, well past that.
PAGE_MAX_BYTES = 2_000_000
_HOSTS = frozenset({"tiffxdan.com", "www.tiffxdan.com"})
_JSON_LD_BLOCK = re.compile(
    r"<script[^>]*type=[\"']application/ld\+json[\"'][^>]*>(.*?)</script>", re.S | re.I
)

PAGE_UNREACHABLE = (
    "The Tiff x Dan page could not be reached, answered with an error, or was too slow."
)
NO_VIDEO_ON_PAGE = "The Tiff x Dan page names no YouTube video."
SEVERAL_VIDEOS_ON_PAGE = (
    "The Tiff x Dan page names more than one YouTube video, so none was picked."
)


def is_workout_page(url: str) -> bool:
    """True for an http or https link to a page under tiffxdan.com's ``/workouts/``,
    such as ``https://tiffxdan.com/workouts/cardio-low-impact``."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return False
    segments = [segment for segment in parts.path.split("/") if segment]
    return (
        parts.scheme in ("http", "https")
        and host in _HOSTS
        and len(segments) == 2
        and segments[0] == "workouts"
    )


def fetch_page_video_id(url: str, *, timeout_seconds: float = PAGE_TIMEOUT_SECONDS) -> str:
    """The id of the YouTube video the workout page at ``url`` names.

    Precondition: ``is_workout_page(url)``.

    Postcondition: the id matches ``youtube.VIDEO_ID_PATTERN``.

    Reads the page's JSON-LD blocks and takes the ``embedUrl`` (or else ``contentUrl``)
    of each ``VideoObject`` that is a YouTube link. Raises ``VideoLookupError``, with
    the original exception hidden, when the page can't be had (``PAGE_UNREACHABLE``),
    names no YouTube video (``NO_VIDEO_ON_PAGE``), or names more than one
    (``SEVERAL_VIDEOS_ON_PAGE``): it never guesses.
    """
    request = Request(url, headers={"User-Agent": "apple-health-mcp", "Accept": "text/html"})
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            html = response.read(PAGE_MAX_BYTES).decode("utf-8", errors="replace")
    except (OSError, HTTPException, ValueError):  # unreachable, error status, garbled
        raise VideoLookupError(PAGE_UNREACHABLE) from None
    return _video_id_in(html)


def _video_id_in(html: str) -> str:
    """The one YouTube id named by ``html``'s JSON-LD ``VideoObject``s."""
    ids = set()
    for block in _JSON_LD_BLOCK.findall(html):
        try:
            data = json.loads(block)
        except ValueError:
            continue  # a broken block says nothing about the video
        for video in _video_objects(data):
            link = video.get("embedUrl") or video.get("contentUrl")
            video_id = video_id_from_url(link) if isinstance(link, str) else None
            if video_id is not None:
                ids.add(video_id)
    if not ids:
        raise VideoLookupError(NO_VIDEO_ON_PAGE)
    if len(ids) > 1:
        raise VideoLookupError(SEVERAL_VIDEOS_ON_PAGE)
    (video_id,) = ids
    return video_id


def _video_objects(data: object) -> list[dict]:
    """Every object typed ``VideoObject`` anywhere in a JSON-LD value: at the top,
    in a list, under ``@graph``, or nested in another object's property. ``@type`` may
    be one name or a list of names."""
    if isinstance(data, list):
        return [found for item in data for found in _video_objects(item)]
    if not isinstance(data, dict):
        return []
    kind = data.get("@type")
    kinds = kind if isinstance(kind, list) else [kind]
    found = [data] if "VideoObject" in kinds else []
    return found + [nested for value in data.values() for nested in _video_objects(value)]
