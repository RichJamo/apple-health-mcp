"""Tests for the training journal's storage (journal.py).

Four groups:
  1. round trip — an entry reads back as it was logged, newest first, within a window
     that includes both ends;
  2. the file   — a new journal is created and stamped, even by two writers at once;
     reopening it writes nothing; importing or rebuilding the health database beside
     it leaves it alone; and a file at another version is refused untouched, never as
     the health database's "delete and import again" error;
  3. refusals   — an invalid entry is refused in fixed words, and nothing is stored;
  4. the file's own rules — the table refuses an effort out of range and an empty
     entry, for any writer.

Synthetic entries only, never real health data. "Today" is fixed.
"""

import hashlib
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from apple_health_mcp.db import SCHEMA_VERSION, SchemaVersionError, connect, init_schema
from apple_health_mcp.ingest import import_export, import_samples
from apple_health_mcp.journal import (
    JOURNAL_FILE_NAME,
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

FIXTURES = Path(__file__).parent / "fixtures"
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


def test_the_longest_note_and_link_allowed_are_accepted(tmp_path):
    path = tmp_path / "journal.sqlite"
    longest_link = "https://example.com/" + "v" * (
        VIDEO_URL_MAX_CHARS - len("https://example.com/")
    )
    entry = _entry(note="x" * NOTE_MAX_CHARS, video_url=longest_link)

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


def test_two_first_writers_at_once_both_succeed(tmp_path):
    """The SDK runs tool calls on worker threads, so the first two entries ever logged
    can open a new journal at the same moment. Both must be set up and stored. Each
    round starts both writers together at a barrier; before the set-up ran in one
    transaction, nearly every round lost one of them."""
    for round_number in range(20):
        path = tmp_path / f"journal-{round_number}.sqlite"
        start_together = threading.Barrier(2)
        failures: list[BaseException] = []

        def first_write(effort: int, path=path, start_together=start_together) -> None:
            start_together.wait()
            try:
                _log(path, _entry(effort=effort))
            except BaseException as failure:  # collected, then asserted below
                failures.append(failure)

        writers = [threading.Thread(target=first_write, args=(effort,)) for effort in (3, 4)]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join()

        assert failures == []
        assert sorted(entry.effort for entry in _read(path)) == [3, 4]


class _StopsAtTheStamp(sqlite3.Connection):
    """A connection that fails when the set-up stamps the version: after the table is
    created, before the commit. Stands in for a stop part-way, without threads or a
    killed process."""

    def execute(self, sql, *parameters):
        if sql.startswith("PRAGMA user_version ="):
            raise RuntimeError("stopped part-way (synthetic)")
        return super().execute(sql, *parameters)


def test_a_first_set_up_stopped_part_way_leaves_an_empty_journal(tmp_path, monkeypatch):
    """Not a table at version 0, which every later call would refuse as another
    version: an empty journal, which a reader takes as nothing logged and the next log
    sets up."""
    path = tmp_path / "journal.sqlite"
    real_connect = sqlite3.connect
    with monkeypatch.context() as patch:
        patch.setattr(
            sqlite3, "connect", lambda target: real_connect(target, factory=_StopsAtTheStamp)
        )
        with pytest.raises(RuntimeError, match="stopped part-way"):
            connect_for_writing(path)

    assert _user_version(path) == 0
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone() == (0,)
    with pytest.raises(FileNotFoundError):
        connect_read_only(path)

    _log(path, _entry())
    assert _read(path) == [_entry()]


def test_an_empty_journal_file_reads_as_nothing_logged_and_is_left_alone(tmp_path):
    path = tmp_path / "journal.sqlite"
    path.write_bytes(b"")

    with pytest.raises(FileNotFoundError):
        connect_read_only(path)

    assert path.read_bytes() == b""


def test_importing_and_rebuilding_the_health_database_leave_the_journal_alone(tmp_path):
    """The reason the journal has a file of its own: an import (whose mirror deletes
    workouts the export lacks) and a rebuild (delete the database, import again) must
    not change one byte of it."""
    db = tmp_path / "health.sqlite"
    journal_path = db.with_name(JOURNAL_FILE_NAME)
    _log(journal_path, _entry(note="Synthetic: logged before any import."))
    before = journal_path.read_bytes()

    for export in ["recent_sessions_export.xml", "sample_export.xml"]:  # the mirror removes
        import_export(FIXTURES / export, db)
        import_samples(FIXTURES / export, db)
    db.unlink()  # the rebuild remedy
    import_export(FIXTURES / "recent_sessions_export.xml", db)

    assert journal_path.read_bytes() == before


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
def test_the_table_itself_refuses_an_effort_out_of_range_or_an_empty_entry(tmp_path, values):
    """For any writer that skips add_entry, such as another tool on the same file. Only
    these two of add_entry's rules are in the table; the rest are add_entry's alone."""
    path = tmp_path / "journal.sqlite"
    connect_for_writing(path).close()

    with closing(sqlite3.connect(path)) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO journal_entries (session_date, logged_utc, effort, note)"
            " VALUES (?, ?, ?, ?)",
            values,
        )
