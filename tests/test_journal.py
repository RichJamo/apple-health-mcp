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
     entry, for any writer;
  5. video details — kept once per video and never changed; a version 1 journal is
     upgraded by the next log with every entry kept, and read as it is until then; a
     file at a journal version but with other tables is refused.
  6. page videos — which video a workout page shows is remembered once and never
     changed; a version 2 journal is upgraded to hold it, keeping its videos.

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
    add_page_video,
    add_video,
    connect_for_writing,
    connect_read_only,
    entries_between,
    stored_page_videos,
    stored_videos,
)
from apple_health_mcp.youtube import VideoDetails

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


# --- 5. video details, and the upgrade from version 1 ----------------------------------

# Version 1's one table, exactly as that version created it. Frozen here, so this test
# keeps saying what a version 1 journal holds after the code moves on.
_VERSION_1_TABLE = """
    CREATE TABLE journal_entries (
        id            INTEGER PRIMARY KEY,
        session_date  TEXT NOT NULL,
        logged_utc    TEXT NOT NULL,
        effort        INTEGER CHECK (effort BETWEEN 1 AND 10),
        note          TEXT,
        video_url     TEXT,
        session_id    TEXT,
        CHECK (effort IS NOT NULL OR note IS NOT NULL OR video_url IS NOT NULL)
    )
"""


def _version_1_journal(path, *entries: JournalEntry) -> None:
    """A journal as version 1 left it: its one table holding ``entries``, stamped 1."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(_VERSION_1_TABLE)
        for entry in entries:
            conn.execute(
                "INSERT INTO journal_entries"
                " (session_date, logged_utc, effort, note, video_url, session_id)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    entry.session_date.isoformat(),
                    entry.logged_utc.isoformat(timespec="seconds"),
                    entry.effort,
                    entry.note,
                    entry.video_url,
                    entry.session_id,
                ),
            )
        conn.execute("PRAGMA user_version = 1")
        conn.commit()


def _raw_entries(path) -> list[tuple]:
    """Every column of every entry row, as SQLite holds it."""
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT * FROM journal_entries ORDER BY id").fetchall()


def _video(video_id: str = "synthetic01", **fields: str) -> VideoDetails:
    return VideoDetails(
        **{
            "video_id": video_id,
            "title": "Synthetic 30 Min Full Body Workout",
            "channel": "Synthetic Fitness",
            "description": "Synthetic: 8 moves, 40 s on, 20 s off.",
            **fields,
        }
    )


def _kept(path, video_ids) -> dict[str, VideoDetails]:
    with closing(connect_read_only(path)) as conn:
        return stored_videos(conn, video_ids)


def test_a_kept_video_is_read_back_by_its_id(tmp_path):
    path = tmp_path / "journal.sqlite"
    with closing(connect_for_writing(path)) as conn:
        add_video(conn, _video())

    assert _kept(path, ["synthetic01"]) == {"synthetic01": _video()}


def test_a_kept_video_is_never_changed(tmp_path):
    """A second lookup of the same video, such as two logs racing, adds nothing."""
    path = tmp_path / "journal.sqlite"
    with closing(connect_for_writing(path)) as conn:
        add_video(conn, _video(title="Synthetic first title"))
        add_video(conn, _video(title="Synthetic second title"))

    assert _kept(path, ["synthetic01"])["synthetic01"].title == "Synthetic first title"


def test_only_kept_videos_are_given_back(tmp_path):
    path = tmp_path / "journal.sqlite"
    with closing(connect_for_writing(path)) as conn:
        add_video(conn, _video("synthetic01"))
        add_video(conn, _video("synthetic02"))

    assert set(_kept(path, ["synthetic02", "neverLooked", "synthetic02"])) == {"synthetic02"}
    assert _kept(path, []) == {}


def test_a_version_1_journal_is_upgraded_by_the_next_log_and_keeps_every_entry(tmp_path):
    path = tmp_path / "journal.sqlite"
    older = [_entry(note="Synthetic: logged by version 1.", video_url=VIDEO), _entry(effort=4)]
    _version_1_journal(path, *older)
    rows_before = _raw_entries(path)

    _log(path, _entry(effort=9))
    with closing(connect_for_writing(path)) as conn:
        add_video(conn, _video())

    assert _user_version(path) == JOURNAL_SCHEMA_VERSION
    assert _raw_entries(path)[:2] == rows_before
    assert _read(path) == [_entry(effort=9), *reversed(older)]
    assert _kept(path, ["synthetic01"]) == {"synthetic01": _video()}


def test_a_version_1_journal_reads_as_entries_without_video_details(tmp_path):
    """A reader can't upgrade it, so it reads it as it is, and leaves it so."""
    path = tmp_path / "journal.sqlite"
    _version_1_journal(path, _entry(video_url=VIDEO))
    before = path.read_bytes()

    assert _read(path) == [_entry(video_url=VIDEO)]
    assert _kept(path, ["synthetic01"]) == {}
    assert path.read_bytes() == before


@pytest.mark.parametrize("version", [1, JOURNAL_SCHEMA_VERSION])
def test_a_file_at_a_journal_version_with_other_tables_is_refused_untouched(tmp_path, version):
    """The version alone can't tell a journal: the health database counts from 1 too."""
    path = tmp_path / "journal.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE workouts (id TEXT PRIMARY KEY)")
        conn.execute(f"PRAGMA user_version = {version}")
    before = path.read_bytes()

    for connect_to in (connect_for_writing, connect_read_only):
        with pytest.raises(JournalVersionError):
            connect_to(path)

    assert path.read_bytes() == before


def test_a_reader_during_the_first_set_up_never_sees_another_version(tmp_path):
    """Read while a first log sets the journal up, a reader finds nothing yet or the
    journal set up, never a mix of the two, which would read as another version."""
    failures: list[BaseException] = []
    for round_number in range(20):
        path = tmp_path / f"journal-{round_number}.sqlite"
        path.touch()  # the file exists, empty, so the reader opens it from the start
        writer = threading.Thread(target=_log, args=(path, _entry()))
        writer.start()
        while writer.is_alive():
            try:
                connect_read_only(path).close()
            except FileNotFoundError:
                pass  # empty, not yet set up: nothing logged
            except BaseException as failure:  # noqa: BLE001 - collected, asserted below
                failures.append(failure)
        writer.join()

    assert failures == []


def test_an_upgrade_stopped_part_way_leaves_version_1_with_every_entry(tmp_path, monkeypatch):
    """The upgrade runs in one transaction, so a stop before its commit leaves the
    journal as version 1 left it, and the next log upgrades it."""
    path = tmp_path / "journal.sqlite"
    _version_1_journal(path, _entry(note="Synthetic: logged by version 1."))
    rows_before = _raw_entries(path)
    real_connect = sqlite3.connect
    with monkeypatch.context() as patch:
        patch.setattr(
            sqlite3, "connect", lambda target: real_connect(target, factory=_StopsAtTheStamp)
        )
        with pytest.raises(RuntimeError, match="stopped part-way"):
            connect_for_writing(path)

    assert _user_version(path) == 1
    assert _raw_entries(path) == rows_before
    assert _read(path) == [_entry(note="Synthetic: logged by version 1.")]

    _log(path, _entry(effort=9))
    assert _user_version(path) == JOURNAL_SCHEMA_VERSION
    assert _raw_entries(path)[:1] == rows_before


def test_two_writers_upgrading_at_once_both_succeed(tmp_path):
    """As for two first writers: both find version 1, one upgrades, the other waits
    for it and then finds the upgrade done."""
    for round_number in range(20):
        path = tmp_path / f"journal-{round_number}.sqlite"
        _version_1_journal(path, _entry(effort=2))
        start_together = threading.Barrier(2)
        failures: list[BaseException] = []

        def upgrading_write(effort: int, path=path, start_together=start_together) -> None:
            start_together.wait()
            try:
                _log(path, _entry(effort=effort))
            except BaseException as failure:  # collected, then asserted below
                failures.append(failure)

        writers = [threading.Thread(target=upgrading_write, args=(effort,)) for effort in (3, 4)]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join()

        assert failures == []
        assert _user_version(path) == JOURNAL_SCHEMA_VERSION
        assert sorted(entry.effort for entry in _read(path)) == [2, 3, 4]


def test_sqlites_own_tables_dont_stop_a_journal_being_opened(tmp_path):
    """ANALYZE, which a SQLite browser may run, adds sqlite_stat1 to the file."""
    path = tmp_path / "journal.sqlite"
    _log(path, _entry())
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("ANALYZE")
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master")}
    assert "sqlite_stat1" in tables

    _log(path, _entry(effort=3))

    assert [entry.effort for entry in _read(path)] == [3, 7]


# --- 6. page videos, and the upgrade from version 2 ------------------------------------

PAGE = "https://tiffxdan.com/workouts/synthetic-full-body"

# Version 2's added table, exactly as that version created it.
_VERSION_2_VIDEOS_TABLE = """
    CREATE TABLE videos (
        video_id     TEXT PRIMARY KEY,
        title        TEXT NOT NULL,
        channel      TEXT NOT NULL,
        description  TEXT NOT NULL
    )
"""


def _version_2_journal(path, *entries: JournalEntry, video: VideoDetails) -> None:
    """A journal as version 2 left it: entries, one kept video, stamped 2."""
    _version_1_journal(path, *entries)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(_VERSION_2_VIDEOS_TABLE)
        conn.execute(
            "INSERT INTO videos VALUES (?, ?, ?, ?)",
            (video.video_id, video.title, video.channel, video.description),
        )
        conn.execute("PRAGMA user_version = 2")
        conn.commit()


def _pages(path, page_urls) -> dict[str, str]:
    with closing(connect_read_only(path)) as conn:
        return stored_page_videos(conn, page_urls)


def test_a_pages_video_is_remembered_once_and_never_changed(tmp_path):
    path = tmp_path / "journal.sqlite"
    with closing(connect_for_writing(path)) as conn:
        add_page_video(conn, PAGE, "synthetic01")
        add_page_video(conn, PAGE, "synthetic02")

    assert _pages(path, [PAGE, "https://tiffxdan.com/workouts/never-looked"]) == {
        PAGE: "synthetic01"
    }
    assert _pages(path, []) == {}


def test_a_version_2_journal_is_upgraded_by_the_next_log_keeping_entries_and_videos(tmp_path):
    path = tmp_path / "journal.sqlite"
    _version_2_journal(path, _entry(video_url=VIDEO), video=_video())
    rows_before = _raw_entries(path)

    with closing(connect_for_writing(path)) as conn:
        add_page_video(conn, PAGE, "synthetic01")

    assert _user_version(path) == JOURNAL_SCHEMA_VERSION == 3
    assert _raw_entries(path) == rows_before
    assert _kept(path, ["synthetic01"]) == {"synthetic01": _video()}
    assert _pages(path, [PAGE]) == {PAGE: "synthetic01"}


@pytest.mark.parametrize("version", [1, 2])
def test_an_older_journal_reads_as_having_no_page_videos(tmp_path, version):
    path = tmp_path / "journal.sqlite"
    if version == 1:
        _version_1_journal(path, _entry(video_url=PAGE))
    else:
        _version_2_journal(path, _entry(video_url=PAGE), video=_video())
    before = path.read_bytes()

    assert _read(path) == [_entry(video_url=PAGE)]
    assert _pages(path, [PAGE]) == {}
    assert path.read_bytes() == before


def test_a_file_at_version_2_with_version_3s_tables_is_refused(tmp_path):
    """Tables and version must agree both ways: here the tables are a later version's."""
    path = tmp_path / "journal.sqlite"
    _log(path, _entry())
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA user_version = 2")
    before = path.read_bytes()

    for connect_to in (connect_for_writing, connect_read_only):
        with pytest.raises(JournalVersionError):
            connect_to(path)
    assert path.read_bytes() == before
