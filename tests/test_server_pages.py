"""Tests for logging a Tiff x Dan workout page through the server: the page's YouTube
video is found once, remembered, looked up, and read back with the entry.

Through a real MCP client, in-process, as in tests/test_server_journal.py. Nothing
reaches the internet: stand-in functions answer for the page fetch and for YouTube,
and record what they were asked. Synthetic entries only.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from mcp import Client

from apple_health_mcp.server import PAGE_LOOKUPS_OFF, build_server, main
from apple_health_mcp.tiffxdan import NO_VIDEO_ON_PAGE
from apple_health_mcp.youtube import UNREACHABLE, VideoDetails, VideoLookupError

pytestmark = pytest.mark.anyio

TODAY = date(2026, 3, 25)
NOW = datetime(2026, 3, 25, 18, 30, 5, tzinfo=UTC)
PAGE = "https://tiffxdan.com/workouts/synthetic-full-body"
DETAILS = VideoDetails(
    video_id="synthetic01",
    title="Synthetic Full Body Dumbbell HIIT",
    channel="Synthetic Fitness",
    description="Synthetic: four circuits, no jumping.",
)
AS_CLAUDE_SEES_IT = {
    "title": DETAILS.title,
    "channel": DETAILS.channel,
    "description": DETAILS.description,
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


class _StandIns:
    """Answer in place of the page fetch and of YouTube, and record each question.
    An answer may be an exception, raised when asked."""

    def __init__(self) -> None:
        self.page_answer: str | BaseException = "synthetic01"
        self.video_answer: VideoDetails | BaseException = DETAILS
        self.pages_asked: list[str] = []
        self.videos_asked: list[str] = []

    def find_page_video(self, page_url: str) -> str:
        self.pages_asked.append(page_url)
        return _give(self.page_answer)

    def look_up_video(self, video_id: str) -> VideoDetails:
        self.videos_asked.append(video_id)
        return _give(self.video_answer)


def _give(answer):
    if isinstance(answer, BaseException):
        raise answer
    return answer


def _server(db: Path, stand_ins: _StandIns):
    return build_server(
        db,
        today=lambda: TODAY,
        now=lambda: NOW,
        look_up_video=stand_ins.look_up_video,
        find_page_video=stand_ins.find_page_video,
    )


async def _log(db: Path, stand_ins: _StandIns, url: str = PAGE) -> dict:
    async with Client(_server(db, stand_ins)) as client:
        result = await client.call_tool(
            "log_feedback", {"session_date": "2026-03-24", "video_url": url}
        )
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


async def _read(db: Path, stand_ins: _StandIns) -> dict:
    async with Client(_server(db, stand_ins)) as client:
        result = await client.call_tool("training_journal", {})
    return json.loads(result.content[0].text)


async def test_a_workout_pages_video_is_found_looked_up_and_read_back(tmp_path):
    db = tmp_path / "health.sqlite"
    stand_ins = _StandIns()

    logged = await _log(db, stand_ins)
    read = await _read(db, stand_ins)

    assert stand_ins.pages_asked == [PAGE]
    assert stand_ins.videos_asked == ["synthetic01"]
    assert logged["logged"]["video_id"] == "synthetic01"
    assert logged["video"] == AS_CLAUDE_SEES_IT
    assert "why_no_video_details" not in logged
    assert [(e["video_url"], e["video_id"]) for e in read["entries"]] == [(PAGE, "synthetic01")]
    assert read["videos"] == {"synthetic01": AS_CLAUDE_SEES_IT}


async def test_a_page_logged_again_is_neither_fetched_nor_looked_up_again(tmp_path):
    db = tmp_path / "health.sqlite"
    stand_ins = _StandIns()

    await _log(db, stand_ins)
    again = await _log(db, stand_ins)

    assert stand_ins.pages_asked == [PAGE]
    assert stand_ins.videos_asked == ["synthetic01"]
    assert again["video"] == AS_CLAUDE_SEES_IT


async def test_the_same_video_by_page_and_by_youtube_link_is_looked_up_once(tmp_path):
    db = tmp_path / "health.sqlite"
    stand_ins = _StandIns()

    await _log(db, stand_ins, "https://youtu.be/synthetic01")
    await _log(db, stand_ins, PAGE)
    read = await _read(db, stand_ins)

    assert stand_ins.videos_asked == ["synthetic01"]
    assert [e["video_id"] for e in read["entries"]] == ["synthetic01", "synthetic01"]
    assert list(read["videos"]) == ["synthetic01"]


async def test_a_page_that_cant_be_read_still_logs_the_entry_and_is_tried_again(tmp_path):
    db = tmp_path / "health.sqlite"
    stand_ins = _StandIns()
    stand_ins.page_answer = VideoLookupError(NO_VIDEO_ON_PAGE)

    failed = await _log(db, stand_ins)
    stand_ins.page_answer = "synthetic01"
    retried = await _log(db, stand_ins)
    read = await _read(db, stand_ins)

    assert (failed["logged"]["video_id"], failed["video"]) == (None, None)
    assert failed["why_no_video_details"] == NO_VIDEO_ON_PAGE
    assert stand_ins.pages_asked == [PAGE, PAGE]
    assert retried["video"] == AS_CLAUDE_SEES_IT
    # Both entries link the same page, so both now show its video.
    assert [e["video_id"] for e in read["entries"]] == ["synthetic01", "synthetic01"]


async def test_a_found_page_whose_video_lookup_fails_keeps_the_page_and_says_why(tmp_path):
    """The page's answer is kept, so the next log asks YouTube only."""
    db = tmp_path / "health.sqlite"
    stand_ins = _StandIns()
    stand_ins.video_answer = VideoLookupError(UNREACHABLE)

    failed = await _log(db, stand_ins)
    stand_ins.video_answer = DETAILS
    retried = await _log(db, stand_ins)

    assert failed["logged"]["video_id"] == "synthetic01"
    assert failed["why_no_video_details"] == UNREACHABLE
    assert stand_ins.pages_asked == [PAGE]
    assert stand_ins.videos_asked == ["synthetic01", "synthetic01"]
    assert retried["video"] == AS_CLAUDE_SEES_IT


async def test_by_default_no_page_is_fetched(tmp_path):
    """A server built without a page lookup, as tests build it, never fetches one."""
    db = tmp_path / "health.sqlite"
    async with Client(build_server(db, today=lambda: TODAY, now=lambda: NOW)) as client:
        result = await client.call_tool(
            "log_feedback", {"session_date": "2026-03-24", "video_url": PAGE}
        )

    reply = json.loads(result.content[0].text)
    assert reply["video"] is None
    assert reply["why_no_video_details"] == PAGE_LOOKUPS_OFF


def test_main_fetches_workout_pages(monkeypatch, tmp_path):
    built: dict = {}

    class _NotRun:
        def run(self) -> None:
            pass

    def stand_in_build(db_path: Path, **options) -> _NotRun:
        built.update(options)
        return _NotRun()

    monkeypatch.setattr("apple_health_mcp.server.build_server", stand_in_build)
    main(["--db", str(tmp_path / "health.sqlite")])

    from apple_health_mcp.tiffxdan import fetch_page_video_id

    assert built["find_page_video"] is fetch_page_video_id
