"""Tests for the server's training-journal tools, ``log_feedback`` and
``training_journal``.

As in tests/test_server.py, they call the tools through a real MCP client, so each
assertion is about what Claude sees: the tools' schemas and hints, the JSON a call
returns, and the text of an error. One launches the server over stdio, to check
where the journal file lands. The tool list itself is pinned in tests/test_server.py.

Synthetic entries only, never real health data. The date and time are passed in, so
no test depends on when it runs.
"""

import hashlib
import json
import logging
import os
import sys
import traceback
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver.exceptions import ToolError

from apple_health_mcp import journal
from apple_health_mcp.ingest import import_export, import_samples
from apple_health_mcp.journal import (
    JOURNAL_FILE_NAME,
    NOTE_MAX_CHARS,
    SESSION_ID_PATTERN,
    VIDEO_URL_MAX_CHARS,
    VIDEO_URL_PATTERN,
    JournalEntry,
)
from apple_health_mcp.server import (
    DEFAULT_DAYS,
    MAX_DAYS,
    _journal_errors_in_plain_words,
    build_server,
)

pytestmark = pytest.mark.anyio

FIXTURE = Path(__file__).parent / "fixtures" / "recent_sessions_export.xml"
TODAY = date(2026, 3, 25)
# With microseconds, so a reply that failed to cut them, as the journal stores it, shows.
NOW = datetime(2026, 3, 25, 18, 30, 5, 123456, tzinfo=UTC)
SESSION_ID = hashlib.sha256(b"synthetic session").hexdigest()
VIDEO = "https://www.youtube.com/watch?v=synthetic01"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _server(db: Path):
    return build_server(db, today=lambda: TODAY, now=lambda: NOW)


async def _call(db: Path, tool: str, arguments: dict | None = None):
    """Call one tool through a real MCP client, in-process."""
    async with Client(_server(db)) as client:
        return await client.call_tool(tool, arguments or {})


def _json(result) -> dict:
    """What a successful call returned, read from the JSON text Claude sees."""
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


def _stored(db: Path) -> list[JournalEntry]:
    """Every entry in the journal beside ``db``, read without the server."""
    with closing(journal.connect_read_only(db.with_name(JOURNAL_FILE_NAME))) as conn:
        return journal.entries_between(conn, date(2000, 1, 1), date(2100, 1, 1))


def _health_database(tmp_path: Path) -> Path:
    db = tmp_path / "health.sqlite"
    import_export(FIXTURE, db)
    import_samples(FIXTURE, db)
    return db


# --- what Claude sees before calling ---------------------------------------------------


async def test_log_feedback_is_offered_as_a_write_that_only_adds(tmp_path):
    """The hints tell a client this tool changes something, but destroys nothing,
    reaches no outside service, and adds again when called again."""
    async with Client(_server(tmp_path / "health.sqlite")) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    tool = tools["log_feedback"]
    hints = tool.annotations
    assert hints is not None
    assert (
        hints.read_only_hint,
        hints.destructive_hint,
        hints.idempotent_hint,
        hints.open_world_hint,
    ) == (False, False, False, False)

    schema = tool.input_schema
    assert schema["required"] == ["session_date"]
    fields = schema["properties"]
    assert (fields["session_date"]["type"], fields["session_date"]["format"]) == ("string", "date")

    def _given(field: str) -> dict:
        """The non-null branch of an optional field's schema."""
        (branch,) = [b for b in fields[field]["anyOf"] if b["type"] != "null"]
        return branch

    assert (_given("effort")["minimum"], _given("effort")["maximum"]) == (1, 10)
    assert (_given("note")["minLength"], _given("note")["maxLength"]) == (1, NOTE_MAX_CHARS)
    assert _given("video_url")["pattern"] == VIDEO_URL_PATTERN
    assert _given("video_url")["maxLength"] == VIDEO_URL_MAX_CHARS
    assert _given("session_id")["pattern"] == SESSION_ID_PATTERN

    description = tool.description or ""
    assert "Never estimate" in description
    assert "can't be changed or deleted" in description


async def test_training_journal_is_offered_read_only_with_its_limits(tmp_path):
    async with Client(_server(tmp_path / "health.sqlite")) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    tool = tools["training_journal"]
    assert tool.annotations is not None and tool.annotations.read_only_hint is True
    description = " ".join((tool.description or "").split())  # line breaks as spaces
    assert "journal" in description.lower()
    assert "more than one session" in description
    assert "wins where the two disagree" in description
    days = tool.input_schema["properties"]["days"]
    assert (days["type"], days["default"], days["minimum"], days["maximum"]) == (
        "integer",
        DEFAULT_DAYS,
        1,
        MAX_DAYS,
    )


async def test_building_the_server_creates_no_journal(tmp_path):
    db = tmp_path / "health.sqlite"

    build_server(db)

    assert not db.with_name(JOURNAL_FILE_NAME).exists()


# --- what a call does ------------------------------------------------------------------


async def test_a_logged_entry_is_read_back_as_claude_sees_it(tmp_path):
    db = tmp_path / "health.sqlite"
    arguments = {
        "session_date": "2026-03-24",
        "effort": 8,
        "note": "Synthetic: legs heavy on the hills.",
        "video_url": VIDEO,
        "session_id": SESSION_ID,
    }
    as_claude_sees_it = {
        "date": "2026-03-24",
        "effort": 8,
        "note": "Synthetic: legs heavy on the hills.",
        "video_url": VIDEO,
        "session_id": SESSION_ID,
        "logged_utc": "2026-03-25T18:30:05+00:00",
    }

    logged = await _call(db, "log_feedback", arguments)
    read = await _call(db, "training_journal")

    assert _json(logged) == {"logged": as_claude_sees_it}
    assert _json(read) == {"entries": [as_claude_sees_it]}


async def test_what_was_not_given_is_null(tmp_path):
    db = tmp_path / "health.sqlite"

    await _call(db, "log_feedback", {"session_date": "2026-03-25", "note": "Easy spin."})

    (entry,) = _json(await _call(db, "training_journal"))["entries"]
    assert (entry["effort"], entry["video_url"], entry["session_id"]) == (None, None, None)


async def test_a_correction_comes_before_what_it_corrects(tmp_path):
    db = tmp_path / "health.sqlite"
    async with Client(_server(db)) as client:
        await client.call_tool("log_feedback", {"session_date": "2026-03-23", "effort": 5})
        await client.call_tool("log_feedback", {"session_date": "2026-03-24", "effort": 8})
        await client.call_tool(
            "log_feedback", {"session_date": "2026-03-24", "effort": 6, "note": "Was a 6."}
        )
        result = await client.call_tool("training_journal", {})

    efforts = [(entry["date"], entry["effort"]) for entry in _json(result)["entries"]]
    assert efforts == [("2026-03-24", 6), ("2026-03-24", 8), ("2026-03-23", 5)]


@pytest.mark.parametrize(
    ("days", "dates"),
    [(1, ["2026-03-25"]), (2, ["2026-03-25", "2026-03-24"])],
)
async def test_the_window_counts_today_as_its_first_day(tmp_path, days, dates):
    db = tmp_path / "health.sqlite"
    async with Client(_server(db)) as client:
        for day in ["2026-03-23", "2026-03-24", "2026-03-25"]:
            await client.call_tool("log_feedback", {"session_date": day, "effort": 5})
        result = await client.call_tool("training_journal", {"days": days})

    assert [entry["date"] for entry in _json(result)["entries"]] == dates


async def test_no_journal_yet_gives_no_entries_and_creates_none(tmp_path):
    db = tmp_path / "health.sqlite"

    result = await _call(db, "training_journal")

    assert _json(result) == {"entries": []}
    assert not db.with_name(JOURNAL_FILE_NAME).exists()


async def test_an_empty_journal_reads_as_no_entries_and_the_next_log_sets_it_up(tmp_path):
    """An empty file is what a first log stopped part-way leaves: not "another
    version", which would send Claude to the owner over nothing."""
    db = tmp_path / "health.sqlite"
    db.with_name(JOURNAL_FILE_NAME).write_bytes(b"")
    async with Client(_server(db)) as client:
        before = await client.call_tool("training_journal", {})
        await client.call_tool("log_feedback", {"session_date": "2026-03-25", "effort": 5})
        after = await client.call_tool("training_journal", {})

    assert _json(before) == {"entries": []}
    assert [entry["effort"] for entry in _json(after)["entries"]] == [5]


async def test_the_journal_is_written_beside_the_health_database(tmp_path):
    db = tmp_path / "data" / "health.sqlite"
    db.parent.mkdir()

    await _call(db, "log_feedback", {"session_date": "2026-03-25", "effort": 5})

    assert sorted(path.name for path in db.parent.iterdir()) == [JOURNAL_FILE_NAME]
    assert [entry.effort for entry in _stored(db)] == [5]


async def test_the_first_two_entries_logged_at_once_are_both_kept(tmp_path):
    """Two calls in flight together on a new journal, as a client may send them: each
    is set up and stored, and neither is told the journal can't be opened."""
    for round_number in range(5):
        db = tmp_path / f"round-{round_number}" / "health.sqlite"
        db.parent.mkdir()
        results = []
        async with Client(_server(db)) as client:

            async def log(effort: int, client=client, results=results) -> None:
                arguments = {"session_date": "2026-03-25", "effort": effort}
                results.append(await client.call_tool("log_feedback", arguments))

            async with anyio.create_task_group() as calls:
                calls.start_soon(log, 3)
                calls.start_soon(log, 4)

        assert [result.is_error for result in results] == [False, False]
        assert sorted(entry.effort for entry in _stored(db)) == [3, 4]


async def test_logging_never_touches_the_health_database(tmp_path):
    db = _health_database(tmp_path)
    before = db.read_bytes()

    await _call(db, "log_feedback", {"session_date": "2026-03-25", "effort": 5})

    assert db.read_bytes() == before


async def test_each_call_opens_the_journal_afresh(tmp_path):
    """A journal replaced mid-session (say, restored from a backup) must be read anew,
    not through a connection held from an earlier call."""
    db = tmp_path / "health.sqlite"
    path = db.with_name(JOURNAL_FILE_NAME)
    async with Client(_server(db)) as client:
        await client.call_tool("log_feedback", {"session_date": "2026-03-24", "effort": 8})
        path.unlink()
        with closing(journal.connect_for_writing(path)) as conn:
            journal.add_entry(
                conn,
                JournalEntry(session_date=TODAY, logged_utc=NOW, note="Restored."),
                today=TODAY,
            )
        result = await client.call_tool("training_journal", {})

    assert [entry["note"] for entry in _json(result)["entries"]] == ["Restored."]


# --- what Claude sees when something is wrong -------------------------------------------
#
# A refused entry is explained in the journal's own fixed words. Every other failure
# gets one of two fixed messages, which never name a file path and never suggest
# deleting, rebuilding or recreating the journal: nothing could restore its entries.


def _assert_said_plainly(result, phrase: str, *, never: list[str], caplog) -> None:
    assert result.is_error
    text = result.content[0].text
    assert phrase in text
    for secret in never:
        assert secret not in text
        assert secret not in caplog.text


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"session_date": "2026-03-26", "effort": 5}, "after today"),
        ({"session_date": "2026-03-25"}, "needs an effort"),
        ({"session_date": "2026-03-25", "note": "   "}, "a note must"),
    ],
    ids=["future-date", "nothing-given", "blank-note"],
)
async def test_an_entry_the_journal_refuses_is_explained_and_not_stored(
    tmp_path, arguments, reason
):
    db = tmp_path / "health.sqlite"

    result = await _call(db, "log_feedback", arguments)

    assert result.is_error
    text = result.content[0].text
    assert "Not logged:" in text
    assert reason in text
    assert _stored(db) == []


@pytest.mark.parametrize(
    ("tool", "arguments", "field"),
    [
        ("log_feedback", {"session_date": "2026-03-25", "effort": 0}, "effort"),
        ("log_feedback", {"session_date": "2026-03-25", "effort": 11}, "effort"),
        ("log_feedback", {"session_date": "2026-03-25", "effort": True}, "effort"),
        ("log_feedback", {"session_date": "not a date", "effort": 5}, "session_date"),
        (
            "log_feedback",
            {"session_date": "2026-03-25", "video_url": "ftp://x.test/v"},
            "video_url",
        ),
        ("log_feedback", {"session_date": "2026-03-25", "session_id": "abc"}, "session_id"),
        (
            "log_feedback",
            {"session_date": "2026-03-25", "note": "x" * (NOTE_MAX_CHARS + 1)},
            "note",
        ),
        ("training_journal", {"days": 0}, "days"),
        ("training_journal", {"days": MAX_DAYS + 1}, "days"),
    ],
    ids=[
        "effort-0",
        "effort-11",
        "effort-true",
        "bad-date",
        "ftp-link",
        "bad-session-id",
        "long-note",
        "days-0",
        "days-too-many",
    ],
)
async def test_inputs_outside_the_schema_are_refused_before_the_tool_runs(
    tmp_path, tool, arguments, field
):
    """Refused by the input schema: the error names the field, not the journal's own
    refusal, and no journal is created."""
    db = tmp_path / "health.sqlite"

    result = await _call(db, tool, arguments)

    assert result.is_error
    text = result.content[0].text
    assert field in text
    assert "Not logged" not in text
    assert not db.with_name(JOURNAL_FILE_NAME).exists()


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("log_feedback", {"session_date": "2026-03-25", "effort": 5}), ("training_journal", {})],
    ids=["log_feedback", "training_journal"],
)
async def test_a_journal_from_another_version_is_reported_plainly_and_left_alone(
    tmp_path, caplog, tool, arguments
):
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "health.sqlite"
    await _call(db, "log_feedback", {"session_date": "2026-03-24", "effort": 8})
    path = db.with_name(JOURNAL_FILE_NAME)
    with closing(journal.connect_for_writing(path)) as conn:
        conn.execute(f"PRAGMA user_version = {journal.JOURNAL_SCHEMA_VERSION + 1}")
    before = path.read_bytes()

    result = await _call(db, tool, arguments)

    _assert_said_plainly(result, "different version", never=[str(tmp_path)], caplog=caplog)
    assert "Ask the owner" in result.content[0].text
    assert "don't delete" in result.content[0].text
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("log_feedback", {"session_date": "2026-03-25", "effort": 5}), ("training_journal", {})],
    ids=["log_feedback", "training_journal"],
)
async def test_a_journal_that_is_not_a_database_is_reported_plainly_and_left_alone(
    tmp_path, caplog, tool, arguments
):
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "health.sqlite"
    path = db.with_name(JOURNAL_FILE_NAME)
    path.write_text("not a database\n", encoding="utf-8")

    result = await _call(db, tool, arguments)

    _assert_said_plainly(result, "can't be opened or read", never=[str(tmp_path)], caplog=caplog)
    assert "don't delete" in result.content[0].text
    assert path.read_text(encoding="utf-8") == "not a database\n"


async def test_a_missing_folder_is_reported_plainly_and_not_created(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "no-such-folder" / "health.sqlite"

    result = await _call(db, "log_feedback", {"session_date": "2026-03-25", "effort": 5})

    _assert_said_plainly(result, "can't be opened or read", never=[str(tmp_path)], caplog=caplog)
    assert not db.parent.exists()


def test_the_original_journal_error_is_marked_not_to_be_shown():
    """As for the health tools: anything that formats the exception chain must leave
    the original error, and the path it may quote, out."""
    secret = "/Users/someone/data/journal.sqlite"
    with pytest.raises(ToolError) as caught, _journal_errors_in_plain_words():
        raise OSError(f"unable to open database file {secret}")

    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True
    assert secret not in "".join(traceback.format_exception(caught.value))


# --- over stdio, as Claude Code starts it ----------------------------------------------


async def test_over_stdio_the_journal_lands_beside_the_db_argument(tmp_path):
    """``--db`` decides where the journal goes; the health database need not exist.
    The server uses the real date, so the entry is for a date long past, and is read
    back from the file rather than through the date window. stderr must stay empty, as
    in the health tools' stdio test."""
    db = tmp_path / "health.sqlite"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "apple_health_mcp.server", "--db", str(db)],
        env=dict(os.environ),
    )

    stderr_file = tmp_path / "stderr.txt"
    with stderr_file.open("w", encoding="utf-8") as errlog:
        async with Client(stdio_client(params, errlog=errlog)) as client:
            result = await client.call_tool(
                "log_feedback", {"session_date": "2026-01-05", "effort": 6}
            )

    assert not result.is_error, result.content[0].text
    assert [(entry.session_date, entry.effort) for entry in _stored(db)] == [(date(2026, 1, 5), 6)]
    assert not db.exists()
    assert stderr_file.read_text(encoding="utf-8") == ""
