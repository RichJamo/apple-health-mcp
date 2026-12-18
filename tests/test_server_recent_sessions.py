"""Tests for the server's ``recent_sessions`` tool: the spec Rich implements against.

As in tests/test_server.py, they call the tool through a real MCP client, in-process,
so each assertion is about what Claude sees: the tool's schema, the JSON a call
returns, and the text of an error. The data is the synthetic
tests/fixtures/recent_sessions_export.xml, and "today" is Wednesday 25 March 2026.

The stdio test and the tool list live in tests/test_server.py.
"""

import json
import logging
import traceback
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError

from apple_health_mcp.db import connect
from apple_health_mcp.ingest import import_export, import_samples
from apple_health_mcp.server import DEFAULT_DAYS, MAX_DAYS, _errors_in_plain_words, build_server

pytestmark = pytest.mark.anyio

FIXTURE = Path(__file__).parent / "fixtures" / "recent_sessions_export.xml"
TODAY = date(2026, 3, 25)

# Not a timestamp, and one whose own parse error would quote it in full. It must never
# reach Claude.
BAD = "2026-03-25T04:00:00+00:00-corrupted"

_EMPTY_EXPORT = '<?xml version="1.0" encoding="UTF-8"?>\n<HealthData>\n</HealthData>\n'

_NO_HEART_RATE = {
    "average_bpm": None,
    "peak_bpm": None,
    "measured_recovery_bpm": None,
    "apple_recovery_estimate_bpm": None,
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _database(tmp_path, export: Path = FIXTURE):
    db = tmp_path / "health.sqlite"
    import_export(export, db)
    import_samples(export, db)
    return db


def _id_of(db, start_utc: str) -> str:
    """The id of the Watch's workout that started at ``start_utc``, as stored."""
    with closing(connect(db)) as conn:
        (workout_id,) = conn.execute(
            "SELECT id FROM workouts WHERE source_name = 'Test Watch' AND start_utc = ?",
            (start_utc,),
        ).fetchone()
    return workout_id


async def _call(db, arguments: dict | None = None):
    """Call recent_sessions through a real MCP client, in-process."""
    async with Client(build_server(db, today=lambda: TODAY)) as client:
        return await client.call_tool("recent_sessions", arguments or {})


def _sessions(result) -> list[dict]:
    """The sessions a successful call returned, read from the JSON text Claude sees."""
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)["sessions"]


# --- what Claude sees before calling ---------------------------------------------------


async def test_recent_sessions_is_offered_read_only_with_its_limits(tmp_path):
    async with Client(build_server(tmp_path / "health.sqlite")) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    tool = tools["recent_sessions"]
    assert tool.annotations is not None and tool.annotations.read_only_hint is True
    assert "session" in (tool.description or "").lower()
    days = tool.input_schema["properties"]["days"]
    assert (days["type"], days["default"], days["minimum"], days["maximum"]) == (
        "integer",
        DEFAULT_DAYS,
        1,
        MAX_DAYS,
    )
    assert (DEFAULT_DAYS, MAX_DAYS) == (14, 365)


# --- what a call returns ---------------------------------------------------------------


async def test_a_week_of_sessions_as_claude_sees_them(tmp_path):
    """Local date and start time, a readable activity, whole numbers throughout
    (rounded, not cut: 300.6 kcal is 301, 25.4 bpm is 25), and null for each figure
    there is nothing to base on. Today's run appears once, though the Watch and an
    app both recorded it."""
    db = _database(tmp_path)

    sessions = _sessions(await _call(db, {"days": 7}))

    assert sessions == [
        {
            "id": _id_of(db, "2026-03-25T04:00:00+00:00"),
            "date": "2026-03-25",
            "start_time": "06:00",
            "activity": "Running",
            "minutes": 30,
            "active_energy_kcal": 301,
            "heart_rate": {
                "average_bpm": 140,
                "peak_bpm": 175,
                "measured_recovery_bpm": 40,
                "apple_recovery_estimate_bpm": 25,
            },
        },
        {
            "id": _id_of(db, "2026-03-18T22:30:00+00:00"),
            "date": "2026-03-19",
            "start_time": "00:30",
            "activity": "Yoga",
            "minutes": 20,
            "active_energy_kcal": None,
            "heart_rate": _NO_HEART_RATE,
        },
    ]


async def test_the_default_is_two_weeks_newest_first(tmp_path):
    """Without ``days``, the last 14 days. The New York walk comes before the yoga
    because it started later, although its local date is earlier (see
    tests/test_recent_sessions.py)."""
    sessions = _sessions(await _call(_database(tmp_path)))

    assert [(s["date"], s["start_time"], s["activity"]) for s in sessions] == [
        ("2026-03-25", "06:00", "Running"),
        ("2026-03-18", "21:00", "Walking"),
        ("2026-03-19", "00:30", "Yoga"),
        ("2026-03-18", "23:30", "High Intensity Interval Training"),
    ]


async def test_no_workouts_gives_no_sessions(tmp_path):
    export = tmp_path / "empty.xml"
    export.write_text(_EMPTY_EXPORT, encoding="utf-8")

    assert _sessions(await _call(_database(tmp_path, export))) == []


@pytest.mark.parametrize("days", [0, MAX_DAYS + 1])
async def test_days_outside_the_limits_are_refused(tmp_path, days):
    """Refused by the input schema, before the tool runs: the error is about
    ``days``, not the "can't read" message the tool would give itself."""
    result = await _call(_database(tmp_path), {"days": days})

    assert result.is_error
    text = result.content[0].text
    assert "days" in text
    assert "can't read" not in text


async def test_each_call_reads_the_database_afresh(tmp_path):
    """As for weekly_training: a database rebuilt between two calls in one session
    must be read anew, not through a connection held from before."""
    export = tmp_path / "empty.xml"
    export.write_text(_EMPTY_EXPORT, encoding="utf-8")
    db = _database(tmp_path, export)
    async with Client(build_server(db, today=lambda: TODAY)) as client:
        first = await client.call_tool("recent_sessions", {})
        db.unlink()
        _database(tmp_path)  # rebuilt mid-session
        second = await client.call_tool("recent_sessions", {})

    assert _sessions(first) == []
    assert len(_sessions(second)) == 4


async def test_calls_never_change_the_database(tmp_path):
    db = _database(tmp_path)
    before = db.read_bytes()

    await _call(db)
    await _call(db, {"days": 1})

    assert db.read_bytes() == before


# --- what Claude sees when something is wrong -------------------------------------------
#
# The same three messages as weekly_training, in the same cases: no exception text,
# no stored value, no row id, no file path, in the reply or in the logs.


def _assert_said_plainly(result, phrase: str, *, never: list[str], caplog) -> None:
    assert result.is_error
    text = result.content[0].text
    assert phrase in text
    for secret in never:
        assert secret not in text
        assert secret not in caplog.text


async def test_a_missing_database_is_reported_without_its_path(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "missing.sqlite"

    result = await _call(db)

    _assert_said_plainly(result, "No health database", never=[str(tmp_path)], caplog=caplog)
    assert not db.exists()


async def test_a_database_from_another_version_is_reported_plainly(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    db = _database(tmp_path)
    with closing(connect(db)) as conn:
        conn.execute("PRAGMA user_version = 1")

    result = await _call(db)

    _assert_said_plainly(result, "different version", never=[str(tmp_path)], caplog=caplog)
    assert "Ask the owner" in result.content[0].text
    assert "don't delete" in result.content[0].text


@pytest.mark.parametrize(
    ("sql", "value"),
    [
        (f"UPDATE workouts SET start_utc = '{BAD}' WHERE activity_type LIKE '%Yoga'", BAD),
        ("UPDATE workouts SET tz = 'Mars/Olympus_Mons'", "Mars/Olympus_Mons"),
        # A heart-rate reading of today's run that is not a number: only the readings
        # path reads it, which weekly_training never does.
        ("UPDATE samples SET value = 'NaN-corrupted'", "NaN-corrupted"),
    ],
    ids=["timestamp", "time-zone", "heart-rate"],
)
async def test_an_unreadable_value_is_reported_without_quoting_it(tmp_path, caplog, sql, value):
    caplog.set_level(logging.DEBUG)
    db = _database(tmp_path)
    with closing(connect(db)) as conn, conn:
        conn.execute(sql)
        workout_ids = [row[0] for row in conn.execute("SELECT id FROM workouts")]

    result = await _call(db)

    _assert_said_plainly(
        result,
        "can't read",
        never=[value, "corrupted", "workouts row", "samples row", *workout_ids],
        caplog=caplog,
    )
    assert "Ask the owner" in result.content[0].text
    assert "don't run it" in result.content[0].text


def test_the_original_error_is_marked_not_to_be_shown():
    """The SDK sends and logs only a ToolError's message, so this guards the rest:
    anything that formats the exception chain, such as a traceback, must leave the
    original error (and the stored value it may quote) out. Shared by both tools."""
    with pytest.raises(ToolError) as caught, _errors_in_plain_words():
        raise ValueError(f"Invalid isoformat string: {BAD!r}")

    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True
    assert BAD not in "".join(traceback.format_exception(caught.value))


async def test_a_file_that_is_not_a_database_is_reported_plainly(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "health.sqlite"
    db.write_text("not a database\n", encoding="utf-8")

    result = await _call(db)

    _assert_said_plainly(result, "can't read", never=[str(tmp_path)], caplog=caplog)
