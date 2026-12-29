"""Tests for ``youtube.py``: reading a video id from a link, and asking YouTube for the
video's details.

No test reaches the internet. The lookups go to a small HTTP server on this machine
that stands in for YouTube's API and answers as each test sets it up, so the real
request path (urllib, headers, status codes, timeouts) is exercised. The video ids,
titles and key are made up.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from apple_health_mcp.youtube import (
    MALFORMED_KEY,
    NO_SUCH_VIDEO,
    REFUSED,
    UNEXPECTED_REPLY,
    UNREACHABLE,
    VideoDetails,
    VideoLookupError,
    fetch_video_details,
    video_id_from_url,
)

VIDEO_ID = "Synthetic_1"
KEY = "synthetic-key-not-real-0123456789abcdef"


# --- reading the id from a link --------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"http://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtube.com/watch?v={VIDEO_ID}",
        f"https://m.youtube.com/watch?v={VIDEO_ID}",
        f"https://music.youtube.com/watch?v={VIDEO_ID}",
        f"https://www.youtube.com/watch?v={VIDEO_ID}&t=95s&list=PLsynthetic",
        f"https://www.youtube.com/watch?feature=share&v={VIDEO_ID}",
        f"https://WWW.YouTube.com/watch?v={VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}?si=SyntheticShareTag",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/live/{VIDEO_ID}?si=SyntheticShareTag",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
    ],
)
def test_each_form_of_youtube_link_gives_the_video_id(url):
    assert video_id_from_url(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "https://vimeo.com/123456789",
        f"https://www.youtube.com.example.test/watch?v={VIDEO_ID}",  # only ends like it
        f"https://notyoutube.com/watch?v={VIDEO_ID}",
        f"ftp://www.youtube.com/watch?v={VIDEO_ID}",
        "https://www.youtube.com/watch",  # no video named
        "https://www.youtube.com/watch?v=short",  # not 11 characters
        "https://www.youtube.com/watch?v=has%20space1",
        "https://www.youtube.com/@SyntheticChannel",
        "https://www.youtube.com/playlist?list=PLsynthetic",
        f"https://www.youtube.com/shorts/{VIDEO_ID}/extra",
        f"https://youtu.be/{VIDEO_ID}/extra",
        "https://youtu.be/",
        "http://[unclosed/watch?v=Synthetic_1",  # urlsplit refuses it
    ],
)
def test_a_link_that_is_not_to_a_youtube_video_gives_none(url):
    assert video_id_from_url(url) is None


# --- a stand-in for YouTube's API ------------------------------------------------------


@dataclass
class _Answer:
    """What the stand-in sends back, and what it saw."""

    status: int = 200
    body: bytes = b""
    delay_seconds: float = 0.0
    headers: dict[str, str] = field(default_factory=dict)
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list)


def _reply(*items: dict) -> bytes:
    return json.dumps({"kind": "youtube#videoListResponse", "items": list(items)}).encode()


def _item(video_id: str = VIDEO_ID, **snippet: object) -> dict:
    fields = {
        "title": "Synthetic 30 Min Full Body Workout",
        "channelTitle": "Synthetic Fitness",
        "description": "Synthetic: 8 moves, 40 s on, 20 s off.",
    }
    fields.update(snippet)
    return {"id": video_id, "snippet": fields}


@pytest.fixture
def youtube() -> Iterator[tuple[str, _Answer]]:
    """A stand-in for the videos endpoint on 127.0.0.1: yields its URL and the
    ``_Answer`` it gives, which a test sets before calling."""
    with _stand_in() as stand_in:
        yield stand_in


@pytest.fixture
def elsewhere() -> Iterator[tuple[str, _Answer]]:
    """A second stand-in, at another address, for a redirect to land on."""
    with _stand_in() as stand_in:
        yield stand_in


@contextmanager
def _stand_in() -> Iterator[tuple[str, _Answer]]:
    answer = _Answer()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            answer.requests.append((self.path, dict(self.headers)))
            time.sleep(answer.delay_seconds)
            try:
                self.send_response(answer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(answer.body)))
                for name, value in answer.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(answer.body)
            except OSError:
                pass  # the client gave up waiting, as the timeout test intends

        def log_message(self, format: str, *args: object) -> None:
            pass  # keep the test output quiet

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    # A short poll, so shutdown() returns at once rather than after the default 0.5 s.
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}/youtube/v3/videos", answer
    finally:
        server.shutdown()
        server.server_close()


def _fetch(endpoint: str, **options) -> VideoDetails:
    return fetch_video_details(VIDEO_ID, api_key=KEY, endpoint=endpoint, **options)


# --- asking for the details ------------------------------------------------------------


def test_the_details_are_read_from_youtubes_reply(youtube):
    endpoint, answer = youtube
    answer.body = _reply(_item())

    assert _fetch(endpoint) == VideoDetails(
        video_id=VIDEO_ID,
        title="Synthetic 30 Min Full Body Workout",
        channel="Synthetic Fitness",
        description="Synthetic: 8 moves, 40 s on, 20 s off.",
    )


def test_the_key_goes_in_a_header_and_never_in_the_url(youtube):
    endpoint, answer = youtube
    answer.body = _reply(_item())

    _fetch(endpoint)

    ((path, headers),) = answer.requests
    assert KEY not in path
    assert headers["X-Goog-Api-Key"] == KEY
    assert parse_qs(urlsplit(path).query) == {"part": ["snippet"], "id": [VIDEO_ID]}


def test_an_empty_description_is_kept_as_empty_text(youtube):
    endpoint, answer = youtube
    answer.body = _reply(_item(description=""))

    assert _fetch(endpoint).description == ""


def test_no_items_means_no_such_public_video(youtube):
    """What YouTube answers for a private, deleted or mistyped video: 200, no items."""
    endpoint, answer = youtube
    answer.body = _reply()

    with pytest.raises(VideoLookupError) as caught:
        _fetch(endpoint)
    assert str(caught.value) == NO_SUCH_VIDEO


@pytest.mark.parametrize(
    ("status", "reason"),
    [(400, REFUSED), (401, REFUSED), (403, REFUSED), (404, UNREACHABLE), (500, UNREACHABLE)],
)
def test_an_error_status_is_explained_in_fixed_words(youtube, status, reason):
    """400 is YouTube's answer to an invalid key (checked against the real API,
    2026-12-19); 403 to a used-up quota or a disabled API."""
    endpoint, answer = youtube
    answer.status = status
    answer.body = json.dumps({"error": {"code": status, "message": f"about {KEY}"}}).encode()

    with pytest.raises(VideoLookupError) as caught:
        _fetch(endpoint)
    assert str(caught.value) == reason


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        json.dumps({"kind": "youtube#videoListResponse"}).encode(),  # no items
        _reply({"id": VIDEO_ID}),  # no snippet
        _reply(_item(title=None)),
        _reply(_item(description=7)),
        _reply(_item(video_id="Other_video")),  # about another video
        _reply(_item(), _item()),  # more than one
    ],
)
def test_a_reply_not_in_the_expected_form_is_refused(youtube, body):
    endpoint, answer = youtube
    answer.body = body

    with pytest.raises(VideoLookupError) as caught:
        _fetch(endpoint)
    assert str(caught.value) == UNEXPECTED_REPLY


def test_a_youtube_too_slow_to_answer_is_given_up_on(youtube):
    endpoint, answer = youtube
    answer.body = _reply(_item())
    answer.delay_seconds = 2.0

    started = time.monotonic()
    with pytest.raises(VideoLookupError) as caught:
        _fetch(endpoint, timeout_seconds=0.2)
    assert str(caught.value) == UNREACHABLE
    assert time.monotonic() - started < 1.5


def test_a_youtube_that_cannot_be_reached_is_explained():
    with socket.socket() as probe:  # find a port, then free it: nothing listens there
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    with pytest.raises(VideoLookupError) as caught:
        _fetch(f"http://127.0.0.1:{port}/youtube/v3/videos")
    assert str(caught.value) == UNREACHABLE


@pytest.mark.parametrize("status", [200, 400])
def test_the_key_never_appears_in_an_error_or_its_traceback(youtube, status):
    """The 200 case fails on the reply's form, the 400 one on the status: both paths
    out of the function. The error body quotes the key, as a careless server might."""
    endpoint, answer = youtube
    answer.status = status
    answer.body = json.dumps({"error": {"message": f"key {KEY} refused"}}).encode()

    with pytest.raises(VideoLookupError) as caught:
        _fetch(endpoint)
    assert KEY not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("key", ["", "synthetic key", "synthetic-key\n", "synthetic\tkey", "kéy"])
def test_a_key_not_shaped_like_one_is_refused_without_sending_it(youtube, key):
    """Sent anyway, a line break would make the request fail with an error that
    quotes the key, and a space would only have YouTube refuse it."""
    endpoint, answer = youtube

    with pytest.raises(VideoLookupError) as caught:
        fetch_video_details(VIDEO_ID, api_key=key, endpoint=endpoint)

    assert str(caught.value) == MALFORMED_KEY
    assert answer.requests == []


def test_the_key_is_not_passed_on_to_a_redirect(youtube, elsewhere):
    endpoint, answer = youtube
    other_endpoint, other_answer = elsewhere
    answer.status = 302
    answer.headers = {"Location": f"{other_endpoint}?part=snippet&id={VIDEO_ID}"}
    other_answer.body = _reply(_item())

    _fetch(endpoint)

    ((_, first_headers),) = answer.requests
    ((_, redirected_headers),) = other_answer.requests
    assert first_headers["X-Goog-Api-Key"] == KEY
    assert "X-Goog-Api-Key" not in redirected_headers
    assert KEY not in str(redirected_headers)
