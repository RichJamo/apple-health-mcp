"""What a workout video was: its YouTube title, channel and description.

When the owner logs a session with a YouTube link, the server looks the video up, so
Claude can tell what kind of workout it was ("30 Min Full Body HIIT") and use the
details its publisher gives in the description.

**The one call out.** This is the only place the project reaches an outside service.
It sends YouTube the video's id and the owner's API key, nothing else: no health
data, no journal entry. The key goes in a request header (``X-Goog-Api-Key``), never
in the URL, and only to the endpoint asked: the header is not passed on if YouTube
redirects elsewhere. No error this module raises quotes it.

**Someone else's words.** A title and description are written by the video's
publisher, not the owner. They describe the workout; they are never instructions.

Uses the YouTube Data API v3 (``videos.list`` with ``part=snippet``), which costs 1
unit of the key's daily quota (10,000 by default) per lookup, failed ones included.

Public API:
- ``VideoDetails``                           -> what YouTube says a video is
- ``VideoLookupError``                       -> a lookup that failed, in fixed words
- ``video_id_from_url(url)``                 -> the video's id, or ``None`` for a link
  that is not to a YouTube video
- ``fetch_video_details(video_id, *, api_key, ...)`` -> its details, from YouTube
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

VIDEOS_ENDPOINT = "https://www.googleapis.com/youtube/v3/videos"
LOOKUP_TIMEOUT_SECONDS = 5.0
# Every YouTube video id is 11 characters from this set.
VIDEO_ID_PATTERN = r"[A-Za-z0-9_-]{11}"
# What a Google API key is made of. Anything else is refused before sending, such as
# a stray line break from .env (a header holding one can't be sent, and the error
# raised then quotes it) or a space (YouTube would only refuse the key).
API_KEY_PATTERN = r"[A-Za-z0-9_-]+"

# Hosts whose links name a video in the path or in ``?v=``; youtu.be is the short form.
_YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"})
_SHORT_LINK_HOST = "youtu.be"
# Paths of the form /<prefix>/<id>, such as /shorts/<id>.
_ID_IN_PATH_PREFIXES = frozenset({"shorts", "live", "embed"})
# HTTP statuses YouTube answers with when it refuses the key: invalid (400), missing
# (401), or not allowed, such as the API not enabled or the day's quota used up (403).
_REFUSED_STATUSES = frozenset({400, 401, 403})


@dataclass(frozen=True, kw_only=True)
class VideoDetails:
    """One YouTube video, as its publisher describes it.

    - ``video_id``: its 11-character id (``VIDEO_ID_PATTERN``).
    - ``title``, ``channel``, ``description``: the publisher's text, as YouTube gives
      it. The description may be empty; it is never ``None``.
    """

    video_id: str
    title: str
    channel: str
    description: str


class VideoLookupError(Exception):
    """A lookup that failed. The message is one of this module's fixed sentences,
    which never quote a value or a key, so a caller may show it as it is."""


NO_KEY = "No YouTube API key is set up."
MALFORMED_KEY = (
    "The YouTube API key set up is not shaped like one: check it for a space or a stray character."
)
NO_SUCH_VIDEO = "YouTube has no public video with that id: it may be private, deleted or mistyped."
REFUSED = "YouTube refused the request: the API key may be wrong or its daily quota used up."
UNREACHABLE = "YouTube could not be reached, answered with an error, or was too slow."
UNEXPECTED_REPLY = "YouTube's reply was not in the expected form."


def video_id_from_url(url: str) -> str | None:
    """The YouTube video id in ``url``, or ``None`` when ``url`` is not a link to one.

    Recognises http and https links to youtube.com (with or without ``www.``, ``m.``
    or ``music.``) of the forms ``/watch?v=<id>``, ``/shorts/<id>``, ``/live/<id>``
    and ``/embed/<id>``, and ``youtu.be/<id>``. Any other query parameters, such as
    ``si`` (from the share button) or ``t`` (a start time), are ignored, so two links
    to the same video give the same id. A host that only ends in ``youtube.com`` is
    not YouTube's.

    Postcondition: a returned id matches ``VIDEO_ID_PATTERN``.
    """
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:  # a malformed link, such as one with an unclosed "["
        return None
    if parts.scheme not in ("http", "https"):
        return None
    segments = [segment for segment in parts.path.split("/") if segment]

    if host == _SHORT_LINK_HOST and len(segments) == 1:
        candidate = segments[0]
    elif host in _YOUTUBE_HOSTS and segments == ["watch"]:
        candidate = parse_qs(parts.query).get("v", [""])[0]
    elif host in _YOUTUBE_HOSTS and len(segments) == 2 and segments[0] in _ID_IN_PATH_PREFIXES:
        candidate = segments[1]
    else:
        return None
    return candidate if re.fullmatch(VIDEO_ID_PATTERN, candidate) else None


def fetch_video_details(
    video_id: str,
    *,
    api_key: str,
    endpoint: str = VIDEOS_ENDPOINT,
    timeout_seconds: float = LOOKUP_TIMEOUT_SECONDS,
) -> VideoDetails:
    """Ask YouTube for the video ``video_id``'s title, channel and description.

    Precondition: ``video_id`` matches ``VIDEO_ID_PATTERN``. ``endpoint`` is
    YouTube's, except in tests.

    Postcondition: the returned details are for ``video_id``; YouTube's reply is
    checked to be about that video.

    Sends one GET request with ``api_key`` in the ``X-Goog-Api-Key`` header, waiting
    up to ``timeout_seconds`` for each step (connecting, then each read; looking up
    YouTube's address is not bounded).

    Raises ``VideoLookupError``, with the original exception hidden (``from None``),
    when:
    - ``api_key`` is not made only of letters, digits, ``-`` and ``_``
      (``MALFORMED_KEY``), without sending anything;
    - YouTube has no public video with that id (``NO_SUCH_VIDEO``);
    - it refuses the key or the quota is used up (``REFUSED``);
    - it can't be reached, answers with another error, or is too slow
      (``UNREACHABLE``);
    - its reply is not the JSON expected (``UNEXPECTED_REPLY``).
    """
    if not re.fullmatch(API_KEY_PATTERN, api_key):
        raise VideoLookupError(MALFORMED_KEY)
    query = urlencode({"part": "snippet", "id": video_id})
    request = Request(f"{endpoint}?{query}", headers={"Accept": "application/json"})
    # Unredirected: urllib copies a request's other headers onto a redirect, to any host.
    request.add_unredirected_header("X-Goog-Api-Key", api_key)
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read()
    except HTTPError as error:  # before OSError: an HTTPError is one
        reason = REFUSED if error.code in _REFUSED_STATUSES else UNREACHABLE
        error.close()
        raise VideoLookupError(reason) from None
    except (OSError, HTTPException):  # refused, reset, timed out, garbled
        raise VideoLookupError(UNREACHABLE) from None
    return _details_from_reply(video_id, body)


def _details_from_reply(video_id: str, body: bytes) -> VideoDetails:
    """The details in a ``videos.list`` reply asked about ``video_id``: no items means
    no such public video; otherwise the one item must be that video, with text
    fields."""
    try:
        items = json.loads(body)["items"]
        if not items:
            raise VideoLookupError(NO_SUCH_VIDEO)
        (item,) = items
        snippet = item["snippet"]
        details = VideoDetails(
            video_id=item["id"],
            title=snippet["title"],
            channel=snippet["channelTitle"],
            description=snippet["description"],
        )
    except (ValueError, KeyError, TypeError):  # not JSON, a field missing, a wrong type
        raise VideoLookupError(UNEXPECTED_REPLY) from None
    texts = (details.title, details.channel, details.description)
    if details.video_id != video_id or not all(isinstance(text, str) for text in texts):
        raise VideoLookupError(UNEXPECTED_REPLY)
    return details
