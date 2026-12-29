"""Tests for the MCP server (server.py): the spec Rich implements against.

They drive the server the way Claude Code does, through a real MCP client
(``mcp.Client``). Most connect to it in-process, which is fast; one launches it as
a subprocess over stdin and stdout, exactly as Claude Code will. So each assertion
is about what Claude would actually see: the tool list, the JSON a call returns, and
the text of an error.

Synthetic data only, never real health data. The date is passed in, so no test
depends on the day it runs, except the subprocess test, which checks shape only.
"""

import json
import logging
import os
import sys
from contextlib import closing
from datetime import date

import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from apple_health_mcp.db import connect
from apple_health_mcp.ingest import import_export, import_samples
from apple_health_mcp.server import MAX_WEEKS, build_server

pytestmark = pytest.mark.anyio

# Wednesday 25 March 2026, in the week of Monday 23 March.
TODAY = date(2026, 3, 25)

# Not a timestamp, and one whose own parse error would quote it in full
# ("Invalid isoformat string: ..."), so a leak of that error would show.
# It must never reach Claude.
BAD = "2026-03-02T04:00:00+00:00-corrupted"


@pytest.fixture
def anyio_backend():
    return "asyncio"


# A run and a surf in the week of 2 March (the surf has no energy figure), nothing in
# the week of 9 March, and a surf in the week of 16 March. The run is there twice, as
# the Watch and an app recorded it: the app's shorter copy must not be counted.
_EXPORT = """<?xml version="1.0" encoding="UTF-8"?>
<!-- SYNTHETIC: three sessions over three weeks. -->
<HealthData>
 <Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="30" durationUnit="min"
          sourceName="Test Watch" startDate="2026-03-02 06:00:00 +0200" endDate="2026-03-02 06:30:00 +0200">
  <MetadataEntry key="HKTimeZone" value="Africa/Johannesburg"/>
  <WorkoutStatistics type="HKQuantityTypeIdentifierActiveEnergyBurned" sum="300.4" unit="kcal"/>
 </Workout>
 <Workout workoutActivityType="HKWorkoutActivityTypeRunning" duration="29" durationUnit="min"
          sourceName="Test App" startDate="2026-03-02 06:00:30 +0200" endDate="2026-03-02 06:29:30 +0200">
  <MetadataEntry key="HKTimeZone" value="Africa/Johannesburg"/>
  <WorkoutStatistics type="HKQuantityTypeIdentifierActiveEnergyBurned" sum="290" unit="kcal"/>
 </Workout>
 <Workout workoutActivityType="HKWorkoutActivityTypeSurfingSports" duration="60.4" durationUnit="min"
          sourceName="Test Watch" startDate="2026-03-05 07:00:00 +0200" endDate="2026-03-05 08:01:00 +0200">
  <MetadataEntry key="HKTimeZone" value="Africa/Johannesburg"/>
 </Workout>
 <Workout workoutActivityType="HKWorkoutActivityTypeSurfingSports" duration="45" durationUnit="min"
          sourceName="Test Watch" startDate="2026-03-16 06:00:00 +0200" endDate="2026-03-16 06:45:00 +0200">
  <MetadataEntry key="HKTimeZone" value="Africa/Johannesburg"/>
  <WorkoutStatistics type="HKQuantityTypeIdentifierActiveEnergyBurned" sum="400.6" unit="kcal"/>
 </Workout>
</HealthData>
"""

_EMPTY_EXPORT = '<?xml version="1.0" encoding="UTF-8"?>\n<HealthData>\n</HealthData>\n'

# What weekly_training returns for _EXPORT on TODAY, oldest first.
_ALL_WEEKS = [
    {
        "week_start": "2026-03-02",
        "sessions": 2,
        "minutes": 90,
        "active_energy_kcal": 300,
        "sessions_by_type": {"Running": 1, "Surfing Sports": 1},
    },
    {
        "week_start": "2026-03-09",
        "sessions": 0,
        "minutes": 0,
        "active_energy_kcal": None,
        "sessions_by_type": {},
    },
    {
        "week_start": "2026-03-16",
        "sessions": 1,
        "minutes": 45,
        "active_energy_kcal": 401,
        "sessions_by_type": {"Surfing Sports": 1},
    },
    {
        "week_start": "2026-03-23",
        "sessions": 0,
        "minutes": 0,
        "active_energy_kcal": None,
        "sessions_by_type": {},
    },
]


def _database(tmp_path, export_text: str = _EXPORT, name: str = "export.xml"):
    export = tmp_path / name
    export.write_text(export_text, encoding="utf-8")
    db = tmp_path / "health.sqlite"
    import_export(export, db)
    import_samples(export, db)
    return db


async def _call(db, arguments: dict | None = None):
    """Call weekly_training through a real MCP client, in-process."""
    async with Client(build_server(db, today=lambda: TODAY)) as client:
        return await client.call_tool("weekly_training", arguments or {})


def _weeks(result) -> list[dict]:
    """The weeks a successful call returned, read from the JSON text Claude sees."""
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)["weeks"]


# --- what Claude sees before calling ---------------------------------------------------


async def test_weekly_training_is_offered_read_only_with_its_limits(tmp_path):
    """Claude reads the tool list when the session starts. The read-only hint lets a
    client know weekly_training changes nothing; the schema tells Claude the limits
    on weeks before it calls. recent_sessions has the same test in
    tests/test_server_recent_sessions.py."""
    async with Client(build_server(tmp_path / "health.sqlite")) as client:
        tools = (await client.list_tools()).tools

    (tool,) = [t for t in tools if t.name == "weekly_training"]
    assert tool.name == "weekly_training"
    assert tool.annotations is not None and tool.annotations.read_only_hint is True
    assert "week" in (tool.description or "").lower()
    weeks = tool.input_schema["properties"]["weeks"]
    assert (weeks["type"], weeks["default"], weeks["minimum"], weeks["maximum"]) == (
        "integer",
        12,
        1,
        MAX_WEEKS,
    )


async def test_building_the_server_opens_nothing(tmp_path):
    """The database may not exist yet when Claude Code starts the server, and
    building it must not create one."""
    db = tmp_path / "health.sqlite"

    build_server(db)

    assert not db.exists()


# --- what a call returns ---------------------------------------------------------------


async def test_weekly_training_returns_every_week_up_to_the_current_one(tmp_path):
    """Readable activity names, whole minutes and kilocalories, null energy for a
    week with no figure, and the empty week between sessions and the empty current
    week both present, so Claude can see a break in training."""
    assert _weeks(await _call(_database(tmp_path))) == _ALL_WEEKS


async def test_weekly_training_keeps_the_most_recent_weeks(tmp_path):
    assert _weeks(await _call(_database(tmp_path), {"weeks": 2})) == _ALL_WEEKS[-2:]


async def test_no_workouts_gives_no_weeks(tmp_path):
    assert _weeks(await _call(_database(tmp_path, _EMPTY_EXPORT))) == []


@pytest.mark.parametrize("weeks", [0, MAX_WEEKS + 1])
async def test_weeks_outside_the_limits_are_refused(tmp_path, weeks):
    result = await _call(_database(tmp_path), {"weeks": weeks})

    assert result.is_error


async def test_each_call_reads_the_database_afresh(tmp_path):
    """The server process lives for the whole Claude Code session. A database
    rebuilt between two calls must be read anew, not through a connection held from
    before. The file is deleted first, as a rebuild does: a held connection would go on
    reading the deleted file, but would see a re-import into the same one."""
    db = _database(
        tmp_path, _EXPORT.replace(_EXPORT[_EXPORT.index(" <Workout") :], "</HealthData>\n")
    )
    async with Client(build_server(db, today=lambda: TODAY)) as client:
        first = await client.call_tool("weekly_training", {})
        db.unlink()
        _database(tmp_path, _EXPORT, "later.xml")  # rebuilt mid-session
        second = await client.call_tool("weekly_training", {})

    assert sum(week["sessions"] for week in _weeks(first)) == 0
    assert sum(week["sessions"] for week in _weeks(second)) == 3


async def test_calls_never_change_the_database(tmp_path):
    db = _database(tmp_path)
    before = db.read_bytes()

    await _call(db)
    await _call(db, {"weeks": 1})

    assert db.read_bytes() == before


# --- what Claude sees when something is wrong -------------------------------------------
#
# Whatever a tool says goes to the AI. Each failure is reported in the server's own
# words: no exception text, no row id, no file path. The logs are checked too, since
# the SDK writes an uncaught exception's whole traceback there.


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
    # Claude may have a shell, so the message must not read as an order to delete.
    assert "Ask the owner" in result.content[0].text
    assert "don't delete" in result.content[0].text


@pytest.mark.parametrize(
    "sql",
    [
        f"UPDATE workouts SET start_utc = '{BAD}'",  # an unreadable stored time
        "UPDATE workouts SET tz = 'Mars/Olympus_Mons'",  # an unreadable stored zone
    ],
    ids=["timestamp", "time-zone"],
)
async def test_an_unreadable_value_is_reported_without_quoting_it(tmp_path, caplog, sql):
    """The case the rules exist for: the error names neither the value nor the row,
    and no traceback carrying either reaches the logs."""
    caplog.set_level(logging.DEBUG)
    db = _database(tmp_path)
    with closing(connect(db)) as conn, conn:
        conn.execute(sql)
        workout_ids = [row[0] for row in conn.execute("SELECT id FROM workouts")]

    result = await _call(db)

    _assert_said_plainly(
        result,
        "can't read",
        never=[BAD, "corrupted", "Mars/Olympus_Mons", "workouts row", *workout_ids],
        caplog=caplog,
    )
    # The report prints a workout's id, so Claude must not run it itself.
    assert "Ask the owner" in result.content[0].text
    assert "don't run it" in result.content[0].text


async def test_a_file_that_is_not_a_database_is_reported_plainly(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "health.sqlite"
    db.write_text("not a database\n", encoding="utf-8")

    result = await _call(db)

    _assert_said_plainly(result, "can't read", never=[str(tmp_path)], caplog=caplog)


# --- how Claude Code runs it -----------------------------------------------------------


async def test_the_server_runs_over_stdio_as_claude_code_starts_it(tmp_path, caplog):
    """Launch ``python -m apple_health_mcp.server --db <path>`` as a subprocess and
    talk to it over stdin and stdout, as Claude Code does.

    No stray print, checked two ways. Text that lands on stdout among the protocol
    messages (a print before ``run()``, or an unflushed one inside a tool, written at
    exit) is skipped and logged by the SDK's client, but Claude Code may not be so
    forgiving. A print inside a tool that is flushed, larger than Python's buffer, or
    run under PYTHONUNBUFFERED goes to stderr, which a client may keep in its logs, so
    stderr must stay empty."""
    caplog.set_level(logging.DEBUG)
    db = _database(tmp_path)
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "apple_health_mcp.server", "--db", str(db)],
        env=dict(os.environ),
    )

    stderr_file = tmp_path / "stderr.txt"
    with stderr_file.open("w", encoding="utf-8") as errlog:
        async with Client(stdio_client(params, errlog=errlog)) as client:
            names = [tool.name for tool in (await client.list_tools()).tools]
            result = await client.call_tool("weekly_training", {"weeks": 1})

    assert sorted(names) == [
        "log_feedback",
        "recent_sessions",
        "training_journal",
        "weekly_training",
    ]
    (week,) = _weeks(result)  # the current week, whatever today is
    assert set(week) == set(_ALL_WEEKS[0])
    assert "Failed to parse JSONRPC message" not in caplog.text
    assert stderr_file.read_text(encoding="utf-8") == ""
