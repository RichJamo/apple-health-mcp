"""Tests for ``tiffxdan.py``: telling a Tiff x Dan workout link, and reading which
YouTube video its page names.

No test reaches the internet: pages come from a small HTTP server on 127.0.0.1 that
serves the synthetic HTML a test sets. The pages are made up, shaped like the real
ones (a JSON-LD ``VideoObject`` with an ``embedUrl``, as seen 2026-12-29).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from apple_health_mcp.tiffxdan import (
    NO_VIDEO_ON_PAGE,
    PAGE_UNREACHABLE,
    SEVERAL_VIDEOS_ON_PAGE,
    fetch_page_video_id,
    is_workout_page,
)
from apple_health_mcp.youtube import VideoLookupError


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://tiffxdan.com/workouts/synthetic-full-body", True),
        ("http://www.tiffxdan.com/workouts/synthetic-full-body?ref=share", True),
        ("https://TIFFXDAN.com/workouts/synthetic-full-body/", True),
        ("https://tiffxdan.com/workouts", False),  # the list, not one workout
        ("https://tiffxdan.com/full-body-dumbbell-workouts", False),
        ("https://tiffxdan.com/workouts/a/b", False),
        ("https://tiffxdan.com.example.test/workouts/synthetic", False),
        ("https://nottiffxdan.com/workouts/synthetic", False),  # only ends like it
        ("ftp://tiffxdan.com/workouts/synthetic", False),
        ("https://www.youtube.com/watch?v=synthetic01", False),
        ("http://[unclosed/workouts/x", False),
    ],
)
def test_only_a_tiff_x_dan_workout_page_counts(url, expected):
    assert is_workout_page(url) is expected


def _page(*json_ld: object) -> str:
    blocks = "".join(
        f'<script type="application/ld+json">{json.dumps(value)}</script>' for value in json_ld
    )
    return f"<html><head><title>Synthetic</title>{blocks}</head><body>Synthetic</body></html>"


def _video(embed: str = "https://www.youtube.com/embed/synthetic01", **fields) -> dict:
    return {"@context": "https://schema.org", "@type": "VideoObject", "embedUrl": embed, **fields}


@pytest.fixture
def site() -> Iterator[tuple[str, dict]]:
    """A stand-in site on 127.0.0.1: yields a page URL and a dict whose ``status`` and
    ``html`` a test sets before fetching."""
    answer = {"status": 200, "html": ""}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = answer["html"].encode()
            self.send_response(answer["status"])
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f"http://{host}:{port}/workouts/synthetic-full-body", answer
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "json_ld",
    [
        [_video()],
        [[_video(), {"@type": "BreadcrumbList"}]],  # a list, as the real page has
        [{"@type": "WebPage", "video": _video()}],  # nested in another object
        [_video(**{"@type": ["VideoObject", "CreativeWork"]})],  # @type as a list
        [{"@graph": [{"@type": "WebPage"}, _video()]}],
        [_video(embed="", contentUrl="https://youtu.be/synthetic01")],
        ["not json at all", _video()],  # a broken block is passed over
        [_video(), _video(embed="https://www.youtube.com/watch?v=synthetic01")],  # same video
    ],
)
def test_the_video_the_page_names_is_found(site, json_ld):
    url, answer = site
    answer["html"] = _page(*json_ld).replace('"not json at all"', "{not json")

    assert fetch_page_video_id(url) == "synthetic01"


@pytest.mark.parametrize(
    "json_ld",
    [
        [],
        [{"@type": "BreadcrumbList"}],
        [_video(embed="https://vimeo.com/123456789")],
        [{"@type": "VideoObject"}],  # no link at all
    ],
)
def test_a_page_naming_no_youtube_video_is_explained(site, json_ld):
    url, answer = site
    answer["html"] = _page(*json_ld)

    with pytest.raises(VideoLookupError) as caught:
        fetch_page_video_id(url)
    assert str(caught.value) == NO_VIDEO_ON_PAGE


def test_a_page_naming_two_videos_picks_neither(site):
    url, answer = site
    answer["html"] = _page(_video(), _video(embed="https://www.youtube.com/embed/synthetic02"))

    with pytest.raises(VideoLookupError) as caught:
        fetch_page_video_id(url)
    assert str(caught.value) == SEVERAL_VIDEOS_ON_PAGE


@pytest.mark.parametrize("status", [404, 500])
def test_an_error_page_is_explained(site, status):
    url, answer = site
    answer["status"] = status
    answer["html"] = _page(_video())

    with pytest.raises(VideoLookupError) as caught:
        fetch_page_video_id(url)
    assert str(caught.value) == PAGE_UNREACHABLE
