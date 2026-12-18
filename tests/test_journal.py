"""Tests for the training journal's storage (journal.py).

Four groups:
  1. round trip — an entry reads back as it was logged, newest first, within a window
     that includes both ends;
  2. the file   — a new journal is created and stamped, reopening it writes nothing,
     and a file at another version is refused untouched, never as the health
     database's "delete and import again" error;
  3. refusals   — an invalid entry is refused in fixed words, and nothing is stored;
  4. the file's own rules — the table refuses what add_entry refuses, for any writer.

Synthetic entries only, never real health data. "Today" is fixed.
"""

import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from apple_health_mcp.db import SCHEMA_VERSION, SchemaVersionError, connect, init_schema
from apple_health_mcp.journal import (
    JOURNAL_SCHEMA_VERSION,
    NOTE_MAX_CHARS,
    VIDEO_URL_MAX_CHARS,
    InvalidEntryError,
    JournalEntry,
    JournalVersionError,
    add_entry,
    connect_for_writing,
    connect_read_only,
    entries_between,
)

TODAY = date(2026, 3, 25)
LOGGED = datetime(2026, 3, 25, 18, 30, 5, tzinfo=UTC)
SESSION_ID = hashlib.sha256(b"synthetic session").hexdigest()
VIDEO = "https://www.youtube.com/watch?v=synthetic01"


def _entry(**fields) -> JournalEntry:
    """An entry for TODAY with an effort of 7, unless ``fields`` say otherwise."""
    return JournalEntry(**{"session_date": TODAY, "logged_utc": LOGGED, "effort": 7, **fields})


def _log(path, *entries: JournalEntry) -> None:
    with closing(connect_for_writing(path)) as conn:
        for entry in entries:
            add_entry(conn, entry, today=TODAY)


def _read(path, first_day: date = date(2026, 1, 1), last_day: date = TODAY) -> list:
    with closing(connect_read_only(path)) as conn:
        return entries_between(conn, first_day, last_day)


def _user_version(path) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


# --- 1. round trip -----------------------------------------------------------------------


def test_an_entry_reads_back_as_it_was_logged(tmp_path):
    path = tmp_path / "journal.sqlite"
    entry = _entry(note="Legs heavy on the hills.", video_url=VIDEO, session_id=SESSION_ID)

    _log(path, entry)

    assert _read(path) == [entry]


def test_the_logged_time_is_kept_to_the_whole_second(tmp_path):
    path = tmp_path / "journal.sqlite"

    _log(path, _entry(logged_utc=LOGGED.replace(microsecond=987654)))

    (entry,) = _read(path)
    assert entry.logged_utc == LOGGED


@pytest.mark.parametrize(
    "fields",
    [
        {"effort": 4},
        {"effort": None, "note": "Easy spin."},
        {"effort": None, "video_url": VIDEO},
    ],
    ids=["effort-only", "note-only", "video-only"],
)
def test_any_one_of_effort_note_or_video_is_enough(tmp_path, fields):
    path = tmp_path / "journal.sqlite"
    entry = _entry(**fields)

    _log(path, entry)

    assert _read(path) == [entry]


def test_newest_session_first_and_a_correction_before_what_it_corrects(tmp_path):
    path = tmp_path / "journal.sqlite"
    older = _entry(session_date=date(2026, 3, 20), effort=5)
    first_word = _entry(session_date=date(2026, 3, 23), effort=8)
    correction = _entry(session_date=date(2026, 3, 23), effort=6, note="Was a 6, not an 8.")

    _log(path, first_word, older, correction)

    assert _read(path) == [correction, first_word, older]


def test_the_window_includes_both_ends_and_nothing_outside(tmp_path):
    path = tmp_path / "journal.sqlite"
    days = [date(2026, 3, 9), date(2026, 3, 10), date(2026, 3, 16), date(2026, 3, 17)]
    _log(path, *(_entry(session_date=day) for day in days))

    shown = _read(path, first_day=date(2026, 3, 10), last_day=date(2026, 3, 16))

    assert [entry.session_date for entry in shown] == [date(2026, 3, 16), date(2026, 3, 10)]


def test_a_reversed_window_is_refused_rather_than_read_as_empty(tmp_path):
    path = tmp_path / "journal.sqlite"
    _log(path, _entry())

    with pytest.raises(ValueError, match="first_day"):
        _read(path, first_day=TODAY, last_day=TODAY - timedelta(days=1))


# --- 2. the file -------------------------------------------------------------------------


def test_a_new_journal_is_created_and_stamped_with_its_version(tmp_path):
    path = tmp_path / "journal.sqlite"

    connect_for_writing(path).close()

    assert _user_version(path) == JOURNAL_SCHEMA_VERSION
    assert _read(path) == []


def test_reopening_a_journal_keeps_its_entries_and_writes_nothing(tmp_path):
    path = tmp_path / "journal.sqlite"
    _log(path, _entry())
    before = path.read_bytes()

    connect_for_writing(path).close()

    assert path.read_bytes() == before
    assert _read(path) == [_entry()]


def test_reading_a_missing_journal_creates_nothing(tmp_path):
    path = tmp_path / "journal.sqlite"

    with pytest.raises(FileNotFoundError):
        connect_read_only(path)

    assert not path.exists()


def test_a_read_only_connection_refuses_writes(tmp_path):
    path = tmp_path / "journal.sqlite"
    _log(path, _entry())

    with closing(connect_read_only(path)) as conn, pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM journal_entries")

    assert _read(path) == [_entry()]


@pytest.mark.parametrize("found", [0, JOURNAL_SCHEMA_VERSION + 1])
def test_a_journal_at_another_version_is_refused_untouched(tmp_path, found):
    """Version 0 with a table in it is a journal this code did not stamp. Neither
    error may be the health database's, whose remedy is to delete the file."""
    path = tmp_path / "journal.sqlite"
    _log(path, _entry())
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"PRAGMA user_version = {found}")
    before = path.read_bytes()

    for connect_to in (connect_for_writing, connect_read_only):
        with pytest.raises(JournalVersionError) as caught:
            connect_to(path)
        assert not isinstance(caught.value, SchemaVersionError)
        assert "delete" not in str(caught.value)

    assert path.read_bytes() == before


def test_the_health_database_is_never_taken_for_a_journal(tmp_path):
    """Should the journal's path ever name the health database, writing is refused
    and the database left as it was."""
    path = tmp_path / "health.sqlite"
    with closing(connect(path)) as conn:
        init_schema(conn)
    assert _user_version(path) == SCHEMA_VERSION
    before = path.read_bytes()

    with pytest.raises(JournalVersionError):
        connect_for_writing(path)

    assert path.read_bytes() == before


# --- 3. refusals -------------------------------------------------------------------------

_TOO_LONG_NOTE = "x" * (NOTE_MAX_CHARS + 1)
_TOO_LONG_VIDEO = "https://example.com/" + "v" * VIDEO_URL_MAX_CHARS


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"session_date": TODAY + timedelta(days=1)}, "after today"),
        ({"effort": None}, "needs an effort"),
        ({"effort": 0}, "effort must be"),
        ({"effort": 11}, "effort must be"),
        ({"effort": True}, "effort must be"),
        ({"effort": 7.5}, "effort must be"),
        ({"note": "   "}, "a note must"),
        ({"note": _TOO_LONG_NOTE}, "a note must"),
        ({"video_url": "ftp://example.com/synthetic-video"}, "a video link must"),
        ({"video_url": "https://example.com/synthetic video"}, "a video link must"),
        ({"video_url": _TOO_LONG_VIDEO}, "a video link must"),
        ({"session_id": "not-a-session-id"}, "a session id must"),
    ],
    ids=[
        "future-date",
        "nothing-given",
        "effort-0",
        "effort-11",
        "effort-bool",
        "effort-fraction",
        "blank-note",
        "long-note",
        "ftp-link",
        "link-with-space",
        "long-link",
        "bad-session-id",
    ],
)
def test_an_invalid_entry_is_refused_in_fixed_words_and_nothing_stored(tmp_path, fields, reason):
    path = tmp_path / "journal.sqlite"

    with closing(connect_for_writing(path)) as conn:
        with pytest.raises(InvalidEntryError) as caught:
            add_entry(conn, _entry(**fields), today=TODAY)

    message = str(caught.value)
    assert reason in message
    for value in fields.values():
        if isinstance(value, str) and value.strip():
            assert value not in message
    assert _read(path, last_day=TODAY + timedelta(days=1)) == []


@pytest.mark.parametrize(
    "logged_utc",
    [
        datetime(2026, 3, 25, 18, 30),
        datetime(2026, 3, 25, 20, 30, tzinfo=timezone(timedelta(hours=2))),
    ],
    ids=["naive", "+02:00"],
)
def test_a_logged_time_not_in_utc_is_the_callers_mistake(tmp_path, logged_utc):
    """Not an InvalidEntryError: the time comes from the code, not from the owner."""
    path = tmp_path / "journal.sqlite"

    with closing(connect_for_writing(path)) as conn:
        with pytest.raises(ValueError) as caught:
            add_entry(conn, _entry(logged_utc=logged_utc), today=TODAY)

    assert not isinstance(caught.value, InvalidEntryError)
    assert _read(path) == []


# --- 4. the file's own rules ---------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        ("2026-03-25", "2026-03-25T18:30:05+00:00", 11, None),
        ("2026-03-25", "2026-03-25T18:30:05+00:00", None, None),
    ],
    ids=["effort-11", "nothing-given"],
)
def test_the_table_itself_refuses_what_add_entry_refuses(tmp_path, values):
    """For any writer that skips add_entry, such as another tool on the same file."""
    path = tmp_path / "journal.sqlite"
    connect_for_writing(path).close()

    with closing(sqlite3.connect(path)) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO journal_entries (session_date, logged_utc, effort, note)"
            " VALUES (?, ?, ?, ?)",
            values,
        )
