"""The training journal: how each session went, in the owner's own words.

This is the one store in the project of data entered by hand rather than derived
from Apple's export, so it is kept out of the health database, in a SQLite file of
its own beside it (``JOURNAL_FILE_NAME``, so ``data/journal.sqlite``). Inside the
health database it would be at risk twice over: the remedy ``db.SchemaVersionError``
gives (delete the database and import again) would erase it, and the import's
mirror, which deletes workouts the export no longer holds and gives an edited
workout a new id, would detach entries keyed by workout id.

**Keyed on the session's local date.** An entry may also carry the session's id
(``analyze.SessionSummary.id``, as the ``recent_sessions`` tool gives it), but only
as a hint, never a foreign key: the id changes when a preferred recording of the
session arrives later or a schema change rebuilds the health database, and an entry
can be logged before its workout reaches any export. Nothing here checks that the
id names a stored workout.

**One date can hold several sessions,** such as a morning surf and evening weights.
An entry names its session by ``session_id`` when known, and otherwise only in its
note: before the next export, neither session has an id to give.

**Append-only.** Entries are added, never changed or deleted. A correction is a
newer entry for the same session: it wins where the two disagree, and the rest of
the older entry stands.

**Effort** is the owner's own rating of how hard the session felt, from 1 (very
easy) to 10 (all-out): a rating of perceived exertion. It is never derived from
heart rate.

**Video details** sit beside the entries, in a table of their own: one row per
YouTube video, its title, channel and description as ``youtube.py`` looked them up,
keyed by the video's id. An entry links to its video by URL, and the id is read from
that URL (``youtube.video_id_from_url``), so every entry for a video shares one row
however its link was written. A row, too, is added once and never changed.

Public API:
- ``JournalEntry``                     -> one entry, as given and as read back
- ``connect_for_writing(path)``        -> open the journal, creating or upgrading it
- ``connect_read_only(path)``          -> open an existing journal for reading only
- ``add_entry(conn, entry, *, today)`` -> store one entry, or refuse it with
  ``InvalidEntryError``
- ``entries_between(conn, first_day, last_day)`` -> those days' entries, newest first
- ``add_video(conn, video)``           -> keep a video's details, unless already kept
- ``stored_videos(conn, video_ids)``   -> the kept details of those videos, by id
- ``add_page_video(conn, page_url, video_id)`` -> remember which video a page shows
- ``stored_page_videos(conn, page_urls)`` -> the remembered videos of those pages
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from os import PathLike

from apple_health_mcp.db import open_read_only
from apple_health_mcp.youtube import VideoDetails

JOURNAL_FILE_NAME = "journal.sqlite"

# The journal's own schema version, recorded in its file's ``user_version`` and
# separate from the health database's ``db.SCHEMA_VERSION``. Unlike that one, a journal
# at another version must never be deleted and rebuilt: nothing could rebuild it.
# Changing its shape needs a migration that keeps every entry. The versions so far:
# 1. ``journal_entries`` only.
# 2. adds ``videos``.
# 3. adds ``page_videos``: which YouTube video a workout page (such as a Tiff x Dan
#    page) shows, for a link that names no video itself.
# Each version only adds tables. An older journal is upgraded by the next
# ``connect_for_writing``, which creates the tables it lacks, and until then reads as
# one with nothing in them.
JOURNAL_SCHEMA_VERSION = 3

# The tables each version holds. A file is taken for a journal only when its tables
# are exactly its version's: the version number alone can't tell, as the health
# database numbers its own versions from 1 too.
_TABLES_AT_VERSION = {
    1: frozenset({"journal_entries"}),
    2: frozenset({"journal_entries", "videos"}),
    3: frozenset({"journal_entries", "videos", "page_videos"}),
}

EFFORT_MIN = 1
EFFORT_MAX = 10
NOTE_MAX_CHARS = 2000
VIDEO_URL_MAX_CHARS = 500
# A web link: http or https, then no spaces. Which site it is on is not checked.
VIDEO_URL_PATTERN = r"^https?://\S+$"
# What ``db.workout_id`` makes: a SHA-256 digest in lowercase hex.
SESSION_ID_PATTERN = r"^[0-9a-f]{64}$"


class JournalVersionError(Exception):
    """The file is not a journal this code can open: it records a schema version this
    code does not know, or holds other tables than its version's (``_TABLES_AT_VERSION``),
    as the health database does.

    Deliberately not a ``db.SchemaVersionError``: that error's remedy is to delete the
    file and import again, which for the journal would destroy entries that nothing can
    restore. So this message gives no remedy; what to do is the owner's call.
    """

    def __init__(self, found: int, expected: int) -> None:
        super().__init__(
            f"journal schema is version {found}, but this code needs version {expected}"
        )
        self.found = found
        self.expected = expected


class InvalidEntryError(ValueError):
    """An entry ``add_entry`` refuses. The message is one of this module's fixed
    sentences: it says what is wrong without quoting the value, so a caller may show it
    as it is."""


@dataclass(frozen=True, kw_only=True)
class JournalEntry:
    """One journal entry.

    - ``session_date``: the local calendar date of the session it is about.
    - ``logged_utc``: when it was logged, timezone-aware, in UTC. Stored to the whole
      second.
    - ``effort``: how hard the session felt to the owner, from ``EFFORT_MIN`` (very
      easy) to ``EFFORT_MAX`` (all-out); ``None`` when they gave no rating.
    - ``note``: their words; ``None`` when they gave none.
    - ``video_url``: a link to a workout video followed in the session; ``None`` when
      there was none.
    - ``session_id``: the session's id as ``recent_sessions`` gave it, a hint only
      (see the module docstring); ``None`` when not known.

    Invariant of every stored entry (``add_entry`` enforces it): at least one of
    ``effort``, ``note`` and ``video_url`` is given.
    """

    session_date: date
    logged_utc: datetime
    effort: int | None = None
    note: str | None = None
    video_url: str | None = None
    session_id: str | None = None


def connect_for_writing(path: str | PathLike[str]) -> sqlite3.Connection:
    """Open the journal at ``path`` for adding entries, creating the file if absent.

    Precondition: the folder ``path`` names a file in exists; it is not created.

    Postconditions: the current version's tables exist and the file records
    ``JOURNAL_SCHEMA_VERSION``. An older journal has had the tables it lacked added,
    every entry and row kept as it was. Opening a journal already at the current
    version writes nothing to it.

    Raises, after closing the connection:
    - ``JournalVersionError`` for any file but a new or empty one (version 0, no
      tables), which is set up, and a journal at a version in ``_TABLES_AT_VERSION``
      holding exactly that version's tables. The file is left as it was. This
      also refuses the health database, should the two paths ever be the same.
    - ``sqlite3.DatabaseError`` when the file is not a SQLite database or cannot be
      opened (``sqlite3.OperationalError``, a subclass, for a missing folder).
    """
    conn = sqlite3.connect(path)
    try:
        _set_up(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def _set_up(conn: sqlite3.Connection) -> None:
    """Create the tables and stamp the version in a new journal; upgrade an older
    one; accept one already at ``JOURNAL_SCHEMA_VERSION`` untouched; refuse
    anything else.

    A new or older journal is checked and set up in one transaction that holds the
    write lock from its start (``BEGIN IMMEDIATE``). So two connections setting up the
    same file at once take turns, and the second finds it done, rather than both
    creating a table. The second waits for the lock up to ``sqlite3.connect``'s
    timeout, 5 seconds. An upgrade stopped part-way rolls back to the version it
    started from, with everything in it intact. A first set-up stopped part-way rolls back to an empty journal (an
    empty file, and after a killed process SQLite's ``journal.sqlite-journal`` beside
    it), never a table at version 0 that every later call would refuse. A reader takes
    an empty journal as nothing logged, and the next call here sets it up and clears
    the leftover file. One narrower window remains: a stop during the commit itself
    can leave pages written with the leftover file beside them, which a read-only
    reader cannot roll back, so it raises ``sqlite3.OperationalError`` until the next
    call here rolls the file back and sets it up.
    """
    if _checked_version(conn) == JOURNAL_SCHEMA_VERSION:
        return  # the usual case: set up already, and nothing is written
    conn.execute("BEGIN IMMEDIATE")
    try:
        _create_or_upgrade(conn)
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def _version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def _checked_version(conn: sqlite3.Connection) -> int:
    """The version of the journal ``conn`` opened: 0 for an empty one, never set up (a
    new file, an empty one, or one whose first set-up stopped part-way), else a
    version in ``_TABLES_AT_VERSION``.

    Raises ``JournalVersionError`` for any other file: one at a version this code
    does not know, or whose tables are not exactly its version's.
    """
    # One statement, so the version and the tables are read at the same moment. Read
    # apart, another connection's set-up could commit in between, and the file would
    # show version 0 with tables: a journal this function would refuse. SQLite's own
    # tables (named sqlite_*, such as sqlite_stat1, which ANALYZE adds) don't count.
    found, table_names = conn.execute(
        "SELECT user_version,"
        " (SELECT json_group_array(name) FROM sqlite_master"
        "  WHERE type = 'table' AND name NOT GLOB 'sqlite_*')"
        " FROM pragma_user_version"
    ).fetchone()
    tables = frozenset(json.loads(table_names))
    if found == 0 and not tables:
        return 0
    if _TABLES_AT_VERSION.get(found) == tables:
        return found
    raise JournalVersionError(found, JOURNAL_SCHEMA_VERSION)


def _create_or_upgrade(conn: sqlite3.Connection) -> None:
    """Inside ``_set_up``'s transaction: create the tables the journal lacks (all of
    them in an empty one), then stamp the version; do nothing if another connection
    did so first; refuse any other file. Existing tables and rows are left exactly as
    they are."""
    found = _checked_version(conn)
    if found == JOURNAL_SCHEMA_VERSION:
        return  # another connection set it up while this one waited for the lock
    present = _TABLES_AT_VERSION.get(found, frozenset())  # none at version 0
    for table, create in _TABLE_CREATORS.items():
        if table not in present:
            create(conn)
    # PRAGMA takes no ? placeholder; the version is our own integer constant. Setting
    # user_version inside a transaction commits or rolls back with it.
    conn.execute(f"PRAGMA user_version = {JOURNAL_SCHEMA_VERSION}")


def _create_entries_table(conn: sqlite3.Connection) -> None:
    # ``id`` is SQLite's rowid, so it grows with each entry: the order they were logged.
    # The two CHECKs put two of add_entry's rules (the effort's range, and an entry
    # not being empty) in the file itself, for any other writer; the rest are
    # add_entry's alone. Version 1 created this same table.
    conn.execute(
        f"""
        CREATE TABLE journal_entries (
            id            INTEGER PRIMARY KEY,
            session_date  TEXT NOT NULL,
            logged_utc    TEXT NOT NULL,
            effort        INTEGER CHECK (effort BETWEEN {EFFORT_MIN} AND {EFFORT_MAX}),
            note          TEXT,
            video_url     TEXT,
            session_id    TEXT,
            CHECK (effort IS NOT NULL OR note IS NOT NULL OR video_url IS NOT NULL)
        )
        """
    )


def _create_videos_table(conn: sqlite3.Connection) -> None:
    # One row per video, keyed by its YouTube id; the text is as YouTube gave it.
    conn.execute(
        """
        CREATE TABLE videos (
            video_id     TEXT PRIMARY KEY,
            title        TEXT NOT NULL,
            channel      TEXT NOT NULL,
            description  TEXT NOT NULL
        )
        """
    )


def _create_page_videos_table(conn: sqlite3.Connection) -> None:
    # Which YouTube video a workout page shows, keyed by the page's link as logged.
    conn.execute(
        """
        CREATE TABLE page_videos (
            page_url  TEXT PRIMARY KEY,
            video_id  TEXT NOT NULL
        )
        """
    )


# Each table's creator, in the order a new journal creates them.
_TABLE_CREATORS = {
    "journal_entries": _create_entries_table,
    "videos": _create_videos_table,
    "page_videos": _create_page_videos_table,
}


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    """Whether the journal ``conn`` opened holds ``table``, judged by its version: an
    older journal read before its upgrade lacks the later tables."""
    return table in _TABLES_AT_VERSION.get(_version(conn), frozenset())


def connect_read_only(path: str | PathLike[str]) -> sqlite3.Connection:
    """Open the existing journal at ``path`` for reading only.

    It opens the file with ``db.open_read_only``, so SQLite refuses every write and a
    missing ``path`` is not created. An older journal, which this connection cannot
    upgrade, is read as it is: the tables it lacks read as empty.

    Raises, after closing the connection:
    - ``FileNotFoundError`` when there is nothing to read, so nothing was ever
      logged: no file at ``path``, or an empty journal (one never set up, as a first
      log that stopped part-way leaves; see ``_set_up``);
    - ``JournalVersionError`` for a file that is neither empty nor a journal at a
      known version (see ``connect_for_writing``);
    - ``sqlite3.DatabaseError`` when the file is not a SQLite database.
    """
    conn, _ = open_read_only(path)
    try:
        found = _checked_version(conn)
    except BaseException:
        conn.close()
        raise
    if found == 0:
        conn.close()
        raise FileNotFoundError(f"the journal at {path} is empty: nothing was logged")
    return conn


def add_entry(conn: sqlite3.Connection, entry: JournalEntry, *, today: date) -> None:
    """Store ``entry`` as a new row, and commit.

    Preconditions: ``conn`` came from ``connect_for_writing``; ``today`` is the
    owner's local date; ``entry.logged_utc`` is timezone-aware UTC (else
    ``ValueError``: a caller's mistake, not the owner's).

    Refuses with ``InvalidEntryError``, storing nothing, an entry that:
    - is for a date after ``today``;
    - has no effort, note or video_url;
    - has an effort that is not a whole number from ``EFFORT_MIN`` to ``EFFORT_MAX``;
    - has a note that is blank, or longer than ``NOTE_MAX_CHARS``;
    - has a video_url that is not an http or https link (``VIDEO_URL_PATTERN``), or
      is longer than ``VIDEO_URL_MAX_CHARS``;
    - has a session_id not shaped like one (``SESSION_ID_PATTERN``).

    Postcondition: one more row, committed. ``entries_between`` reads it back equal
    to ``entry``, with ``logged_utc`` cut to the whole second.
    """
    if entry.logged_utc.utcoffset() != timedelta(0):
        raise ValueError("logged_utc must be timezone-aware UTC")
    _refuse_if_invalid(entry, today)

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
    conn.commit()


def _refuse_if_invalid(entry: JournalEntry, today: date) -> None:
    """Raise ``InvalidEntryError`` for the first rule ``entry`` breaks (see
    ``add_entry``). Each message is fixed text and never quotes the value."""
    if entry.session_date > today:
        raise InvalidEntryError("an entry can't be for a date after today.")
    if entry.effort is None and entry.note is None and entry.video_url is None:
        raise InvalidEntryError("an entry needs an effort rating, a note or a video link.")
    effort = entry.effort
    if effort is not None and (
        isinstance(effort, bool)
        or not isinstance(effort, int)
        or not EFFORT_MIN <= effort <= EFFORT_MAX
    ):
        raise InvalidEntryError(f"effort must be a whole number from {EFFORT_MIN} to {EFFORT_MAX}.")
    note = entry.note
    if note is not None and (not note.strip() or len(note) > NOTE_MAX_CHARS):
        raise InvalidEntryError(
            f"a note must have some text and at most {NOTE_MAX_CHARS} characters;"
            " leave it out if there is none."
        )
    url = entry.video_url
    if url is not None and (
        len(url) > VIDEO_URL_MAX_CHARS or not re.fullmatch(VIDEO_URL_PATTERN, url)
    ):
        raise InvalidEntryError(
            f"a video link must start with http:// or https://, contain no spaces and"
            f" have at most {VIDEO_URL_MAX_CHARS} characters."
        )
    if entry.session_id is not None and not re.fullmatch(SESSION_ID_PATTERN, entry.session_id):
        raise InvalidEntryError(
            "a session id must be one that recent_sessions gave; leave it out if unsure."
        )


def entries_between(
    conn: sqlite3.Connection, first_day: date, last_day: date
) -> list[JournalEntry]:
    """The entries whose ``session_date`` falls from ``first_day`` to ``last_day``,
    both inclusive: the newest session date first, and within one date the most
    recently logged first, so a correction comes before what it corrects.

    Raises ``ValueError`` when ``first_day`` is after ``last_day`` (never an empty
    list, which would read as "nothing logged").
    """
    if first_day > last_day:
        raise ValueError("first_day must not be after last_day")
    rows = conn.execute(
        "SELECT session_date, logged_utc, effort, note, video_url, session_id"
        " FROM journal_entries WHERE session_date BETWEEN ? AND ?"
        " ORDER BY session_date DESC, id DESC",
        (first_day.isoformat(), last_day.isoformat()),
    )
    return [
        JournalEntry(
            session_date=date.fromisoformat(session_date),
            logged_utc=datetime.fromisoformat(logged_utc),
            effort=effort,
            note=note,
            video_url=video_url,
            session_id=session_id,
        )
        for session_date, logged_utc, effort, note, video_url, session_id in rows
    ]


def add_video(conn: sqlite3.Connection, video: VideoDetails) -> None:
    """Keep ``video``'s details, unless a video with its id is kept already: then the
    kept details stand, as rows are never changed. Commits.

    Precondition: ``conn`` came from ``connect_for_writing``, and ``video`` from
    ``youtube.fetch_video_details``.

    Postcondition: ``stored_videos(conn, [video.video_id])`` holds a row for it:
    ``video`` itself, unless one was kept earlier.
    """
    conn.execute(
        "INSERT INTO videos (video_id, title, channel, description) VALUES (?, ?, ?, ?)"
        " ON CONFLICT (video_id) DO NOTHING",
        (video.video_id, video.title, video.channel, video.description),
    )
    conn.commit()


def stored_videos(conn: sqlite3.Connection, video_ids: Iterable[str]) -> dict[str, VideoDetails]:
    """The kept details of the videos in ``video_ids``, keyed by id. A video whose
    details were never kept (its lookup failed, or it was never looked up) is left
    out, so the result may be empty; so is everything from a journal still at
    version 1, which has no videos table yet.

    ``conn`` may come from either ``connect_for_writing`` or ``connect_read_only``.
    """
    wanted = sorted(set(video_ids))
    if not wanted or not _has_table(conn, "videos"):
        return {}
    placeholders = ", ".join("?" * len(wanted))
    rows = conn.execute(
        "SELECT video_id, title, channel, description FROM videos"
        f" WHERE video_id IN ({placeholders})",
        wanted,
    ).fetchall()
    return {
        video_id: VideoDetails(
            video_id=video_id, title=title, channel=channel, description=description
        )
        for video_id, title, channel, description in rows
    }


def add_page_video(conn: sqlite3.Connection, page_url: str, video_id: str) -> None:
    """Remember that the workout page at ``page_url`` shows the YouTube video
    ``video_id``, unless that page is remembered already: then the first answer
    stands, as rows are never changed. Commits.

    Precondition: ``conn`` came from ``connect_for_writing``; ``video_id`` came from
    the page itself (``tiffxdan.fetch_page_video_id``).
    """
    conn.execute(
        "INSERT INTO page_videos (page_url, video_id) VALUES (?, ?)"
        " ON CONFLICT (page_url) DO NOTHING",
        (page_url, video_id),
    )
    conn.commit()


def stored_page_videos(conn: sqlite3.Connection, page_urls: Iterable[str]) -> dict[str, str]:
    """The remembered YouTube id of each page in ``page_urls`` that has one, keyed by
    the page's link exactly as logged. A page never looked up, or whose lookup failed,
    is left out; so is every page in a journal older than version 3.

    ``conn`` may come from either ``connect_for_writing`` or ``connect_read_only``.
    """
    wanted = sorted(set(page_urls))
    if not wanted or not _has_table(conn, "page_videos"):
        return {}
    placeholders = ", ".join("?" * len(wanted))
    rows = conn.execute(
        f"SELECT page_url, video_id FROM page_videos WHERE page_url IN ({placeholders})",
        wanted,
    ).fetchall()
    return dict(rows)
