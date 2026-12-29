"""The MCP server: how Claude Code asks about your training and keeps your journal.

How it runs: Claude Code launches ``python -m apple_health_mcp.server`` as a child
process when a session starts, talks to it over stdin and stdout, and stops it when
the session ends. Register it once, from a folder other than this repo (a session
opened here can read ``data/`` directly; see the README's privacy model), with::

    claude mcp add apple-health -- uv run --directory ~/GitHub/apple-health-mcp \\
        python -m apple_health_mcp.server

Built with the MCP SDK 2.x (``mcp.server.mcpserver.MCPServer``; it was called
``FastMCP`` in 1.x). A tool is a plain Python function registered with
``@server.tool(...)``: its name, docstring and typed arguments become what Claude
reads, and what it returns is sent back as JSON.

Rules every tool here follows. The tests check them from the client's side, so they
catch a connection reused between calls but not one that is merely never closed:
- **Apple's data is read-only.** A tool that reads it opens
  ``db.connect_read_only(db_path)`` and closes it before returning. Nothing is held
  between calls: the process lives for the whole session, and a database re-imported
  meanwhile must be read afresh.
- **The journal is the one thing written, and it is only added to.**
  ``log_feedback`` adds an entry to the training journal (``journal.py``), a file of
  its own beside the health database, so rebuilding that database never touches
  it. No tool changes or deletes an entry. The journal, too, is opened per call and
  closed before returning.
- **Only query results leave.** A tool returns derived figures and the owner's
  journal entries, never raw readings. A session's id may leave too, so Claude can
  refer to a session; an error never names one.
- **Errors are this module's own words.** A tool catches every exception and
  raises ``ToolError`` (``mcp.server.mcpserver.exceptions``) with one of a few
  fixed, plain messages. It never passes on an exception's text, a database row id
  or a file path: whatever a tool says goes to the AI, and the SDK also writes an
  unexpected exception's full traceback to the log. One exception: a journal entry
  refused for what it holds is explained in ``journal.InvalidEntryError``'s words,
  which are fixed sentences that never quote a value.
- **No stray prints.** stdout carries the protocol, so a ``print`` before ``run()``
  corrupts it. While serving, SDK 2.3 points stdout at stderr, but only below Python:
  a ``print`` inside a tool reaches stderr if flushed, larger than Python's buffer, or
  run under ``PYTHONUNBUFFERED``; otherwise it waits in that buffer and lands among
  the protocol messages when the server exits. stderr is no
  safer, as the client may keep it in its logs. So print nothing, and no health
  figure to either stream.

Public API:
- ``build_server(db_path, *, today=date.today, now=...)`` -> the ``MCPServer``, its
  tools bound to ``db_path`` and to the journal beside it. ``today`` and ``now`` (the
  time in UTC) are there so tests can fix the date and the time.
- ``main(argv=None)``                          -> parse ``--db`` and run over stdio
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from apple_health_mcp import journal
from apple_health_mcp.analyze import (
    SessionSummary,
    WeekSummary,
    pad_to_week_of,
    recent_sessions_from_db,
    weekly_summary_from_db,
)
from apple_health_mcp.db import SchemaVersionError, connect_read_only
from apple_health_mcp.journal import (
    EFFORT_MAX,
    EFFORT_MIN,
    JOURNAL_FILE_NAME,
    NOTE_MAX_CHARS,
    SESSION_ID_PATTERN,
    VIDEO_URL_MAX_CHARS,
    VIDEO_URL_PATTERN,
    InvalidEntryError,
    JournalEntry,
    JournalVersionError,
)
from apple_health_mcp.report import activity_label

# How far back weekly_training may look, in weeks: about ten years.
MAX_WEEKS = 520
DEFAULT_WEEKS = 12

# How far back recent_sessions and training_journal may look, in days: a year, about
# 200 sessions at four a week. Every recent_sessions call reads all workouts anyway
# (365 days took under half a second on the real database, 2026-12-18), so the cap
# mainly bounds the size of the reply.
MAX_DAYS = 365
DEFAULT_DAYS = 14


def _utc_now() -> datetime:
    return datetime.now(UTC)


def build_server(
    db_path: Path,
    *,
    today: Callable[[], date] = date.today,
    now: Callable[[], datetime] = _utc_now,
) -> MCPServer:
    """An ``MCPServer`` named "apple-health" with four tools: three read-only
    (``weekly_training``, ``recent_sessions`` and ``training_journal``) and one that
    adds to the training journal (``log_feedback``).

    The journal is ``db_path.with_name(JOURNAL_FILE_NAME)``: ``journal.sqlite`` in the
    health database's folder. Building the server opens nothing and creates nothing;
    neither file need exist yet (a health tool then reports that there is no
    database, ``training_journal`` that there are no entries, and the first
    ``log_feedback`` creates the journal).

    The tool ``weekly_training(weeks: int = DEFAULT_WEEKS)``:
    - ``weeks`` is 1 to ``MAX_WEEKS``, stated in the input schema (pydantic
      ``Field(ge=1, le=MAX_WEEKS)``) so Claude sees the limits before calling.
    - Annotated read-only (``ToolAnnotations(read_only_hint=True)``).
    - Its description tells Claude, in plain words, what one row means: a
      Monday-to-Sunday week in local time, its sessions (a session recorded by two
      sources counted once), minutes, active energy (null when no session has a
      figure, which is not 0) and sessions per activity.
    - Returns ``{"weeks": [...]}``: the last ``weeks`` weeks up to the week that
      contains ``today()`` (``analyze.pad_to_week_of``), oldest first, each
      ``{"week_start": "YYYY-MM-DD", "sessions": int, "minutes": int,
      "active_energy_kcal": int | None, "sessions_by_type": {label: count}}``, with
      minutes and energy rounded to whole numbers and labels from
      ``report.activity_label``. ``{"weeks": []}`` when there are no workouts.
    - On failure, raises ``ToolError`` with a message that:
      - for a missing database, says there is no database yet and to import an
        export first ("No health database");
      - for one built by another version, says so ("different version") and to ask
        the owner to rebuild it;
      - for anything else (an unreadable stored value, a broken file), says the
        database holds something the tool can't read ("can't read") and to ask the
        owner to run the report.
      The last two also tell Claude not to do it itself. Claude reads these messages
      and may have a shell, and the remedy for one deletes the database: repairing
      the database is the owner's call.

    The tool ``recent_sessions(days: int = DEFAULT_DAYS)``:
    - ``days`` is 1 to ``MAX_DAYS``, stated in the input schema as for ``weeks``.
    - Annotated read-only.
    - Its description tells Claude what one entry means: one session (a session
      recorded by two sources appears once), newest first, from the last ``days``
      days by local date, ending today; heart-rate figures are null when there is
      nothing to base them on, and Apple's recovery figure is an estimate.
    - Returns ``{"sessions": [...]}`` from ``analyze.recent_sessions_from_db(conn,
      today=today(), days=days)``, in its order, each::

          {"id": str, "date": "YYYY-MM-DD", "start_time": "HH:MM",
           "activity": label, "minutes": int, "active_energy_kcal": int | None,
           "heart_rate": {"average_bpm": int | None, "peak_bpm": int | None,
                          "measured_recovery_bpm": int | None,
                          "apple_recovery_estimate_bpm": int | None}}

      ``date`` and ``start_time`` are local (``SessionSummary.local_start``), labels
      come from ``report.activity_label``, and every figure is rounded to a whole
      number. ``id`` is the workout's id, a hash rather than a figure: it lets the
      training journal name the session. ``{"sessions": []}`` when none.
    - On failure, raises ``ToolError`` with the same three messages as
      ``weekly_training``, in the same cases. A heart-rate reading stored as a
      value that is not a number counts as an unreadable value ("can't read").

    The tool ``log_feedback(session_date, effort=None, note=None, video_url=None,
    session_id=None)``:
    - Annotated as a write that only adds: not read-only, not destructive, not
      idempotent (a repeated call adds a second entry), and reaching no outside
      service (``open_world_hint=False``).
    - The input schema states ``journal.py``'s limits, so Claude sees them before
      calling: ``session_date`` is a date; ``effort`` is ``EFFORT_MIN`` to
      ``EFFORT_MAX``; ``note`` is 1 to ``NOTE_MAX_CHARS`` characters; ``video_url``
      matches ``VIDEO_URL_PATTERN``, at most ``VIDEO_URL_MAX_CHARS`` characters;
      ``session_id`` matches ``SESSION_ID_PATTERN``.
    - ``effort`` is strict: a whole number only, so ``true`` or ``7.0`` is refused
      rather than read as a number.
    - Its description tells Claude to log only what the owner said, never to
      estimate an effort, to name the session in the note when there is no id and
      more than one that day, and that a correction is a new entry.
    - Adds one entry, logged at ``now()``, with ``journal.add_entry``, through a
      connection from ``journal.connect_for_writing`` opened for this call (the
      first call creates the journal). It never opens the health database.
    - Returns ``{"logged": entry}``, the entry as stored, in the shape
      ``training_journal`` gives.
    - On failure, raises ``ToolError`` with a message that:
      - for an entry ``journal.add_entry`` refuses, starts "Not logged:" and gives
        the ``InvalidEntryError``'s fixed sentence (a date after today, nothing
        given, a blank note);
      - for a journal written at another version, says so ("different version")
        and asks the owner to look at it;
      - for anything else (a broken file, a missing folder), says the training
        journal can't be opened or read, and asks the owner to check it.
      The last two tell Claude not to delete, move, rebuild or recreate the journal:
      nothing can restore its entries.

    The tool ``training_journal(days: int = DEFAULT_DAYS)``:
    - ``days`` is 1 to ``MAX_DAYS``, stated in the input schema as for
      ``recent_sessions``. Annotated read-only.
    - Its description tells Claude what one entry means; that a date can hold more
      than one session, told apart by id or else by the note; that a newer entry for
      a session wins where it disagrees with an older one, which otherwise stands;
      and to match an entry to a session by date when its id is not found.
    - Returns ``{"entries": [...]}`` from ``journal.entries_between`` for the last
      ``days`` days ending ``today()``, in its order, each::

          {"date": "YYYY-MM-DD", "effort": int | None, "note": str | None,
           "video_url": str | None, "session_id": str | None,
           "logged_utc": "YYYY-MM-DDTHH:MM:SS+00:00"}

      ``{"entries": []}`` when nothing was logged in those days, or nothing ever
      (no journal file yet, or an empty one; none is created).
    - On failure, raises ``ToolError`` with the journal's last two messages above.
    """
    server = MCPServer("apple-health")
    journal_path = db_path.with_name(JOURNAL_FILE_NAME)

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def weekly_training(
        weeks: Annotated[
            int,
            Field(
                ge=1,
                le=MAX_WEEKS,
                description="How many weeks to return, ending with the current week.",
            ),
        ] = DEFAULT_WEEKS,
    ) -> dict:
        """Training per week, from the owner's Apple Health data.

        One row per Monday-to-Sunday week, in the local time where each session
        happened, oldest first, ending with the current week. Weeks with no
        training are included, so a break shows. A session dated in the future
        extends the list to its week. Each row gives:
        - week_start: the Monday, as YYYY-MM-DD;
        - sessions: how many sessions started that week (a session recorded by
          both the Watch and an app counts once);
        - minutes: their total duration, in whole minutes;
        - active_energy_kcal: their total active energy, or null when no session
          that week has a figure (null is not 0);
        - sessions_by_type: sessions per activity, such as {"Surfing Sports": 2}.
        """
        with _errors_in_plain_words():
            with closing(connect_read_only(db_path)) as conn:
                summary = weekly_summary_from_db(conn)
            shown = pad_to_week_of(summary, today())[-weeks:]
            return {"weeks": [_week_as_dict(week) for week in shown]}

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def recent_sessions(
        days: Annotated[
            int,
            Field(
                ge=1,
                le=MAX_DAYS,
                description="How many days to look back, counting today as the first.",
            ),
        ] = DEFAULT_DAYS,
    ) -> dict:
        """Recent training sessions, newest first, from the owner's Apple Health data.

        One entry per session that started in the last `days` days, by the local
        date where it happened, ending today. A session recorded by both the Watch
        and an app appears once. Each entry gives:
        - id: the session's id, for referring to it later;
        - date and start_time: local, as YYYY-MM-DD and HH:MM;
        - activity: such as "Running" or "Yoga";
        - minutes: its duration, in whole minutes;
        - active_energy_kcal: its active energy, or null when unknown (null is not 0);
        - heart_rate: average_bpm (Apple's average, or else computed from the
          readings) and peak_bpm (Apple's maximum); measured_recovery_bpm,
          the drop from the peak to the heart rate one minute after the end (it reads
          high when the peak came early or the workout was ended late); and
          apple_recovery_estimate_bpm, Apple's own one-minute figure, an estimate.
          Each is null when there is nothing to base it on.
        """
        with _errors_in_plain_words():
            with closing(connect_read_only(db_path)) as conn:
                sessions = recent_sessions_from_db(conn, today=today(), days=days)
            return {"sessions": [_session_as_dict(session) for session in sessions]}

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def log_feedback(
        session_date: Annotated[
            date,
            Field(description="The session's local date, YYYY-MM-DD: today or earlier."),
        ],
        effort: Annotated[
            int | None,
            # strict: a whole number only. Lax validation would take true as 1.
            Field(
                strict=True,
                ge=EFFORT_MIN,
                le=EFFORT_MAX,
                description="How hard it felt to the owner: 1 very easy, 10 all-out.",
            ),
        ] = None,
        note: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=NOTE_MAX_CHARS,
                description="What the owner said about the session, in their words.",
            ),
        ] = None,
        video_url: Annotated[
            str | None,
            Field(
                max_length=VIDEO_URL_MAX_CHARS,
                pattern=VIDEO_URL_PATTERN,
                description="A link to a workout video the owner followed.",
            ),
        ] = None,
        session_id: Annotated[
            str | None,
            Field(
                pattern=SESSION_ID_PATTERN,
                description="The session's id from recent_sessions, if certain which.",
            ),
        ] = None,
    ) -> dict:
        """Add an entry to the owner's training journal: how a session went.

        Use it when the owner tells you how a session went. Log only what they said,
        and ask rather than guess. Give at least one of effort, note and video_url:
        - session_date: the session's local date, today or earlier;
        - effort: the owner's own rating of how hard it felt, 1 (very easy) to 10
          (all-out). Never estimate one from heart rate or from their words;
        - note: what they said about it, briefly, in their words;
        - video_url: the link to a workout video they followed, if they gave one;
        - session_id: the id from recent_sessions, when it is clear which session
          they mean; leave it out otherwise, such as for a session not yet in the
          data. Without one, if the owner trained more than once that day, start
          the note with which session it is (such as "Evening weights: ...").
        Entries can't be changed or deleted. To correct one, log a new entry for the
        same session with what changed: it wins where the two disagree, and the
        rest of the older entry stands. To withdraw something, such as a wrong video
        link, say so in the new entry's note. Returns the entry as stored.
        """
        entry = JournalEntry(
            session_date=session_date,
            logged_utc=now(),
            effort=effort,
            note=note,
            video_url=video_url,
            session_id=session_id,
        )
        with _journal_errors_in_plain_words():
            with closing(journal.connect_for_writing(journal_path)) as conn:
                journal.add_entry(conn, entry, today=today())
        return {"logged": _entry_as_dict(entry)}

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def training_journal(
        days: Annotated[
            int,
            Field(
                ge=1,
                le=MAX_DAYS,
                description="How many days to look back, counting today as the first.",
            ),
        ] = DEFAULT_DAYS,
    ) -> dict:
        """The owner's training journal: how their sessions went, in their words.

        Entries for sessions in the last `days` days, by the session's local date,
        ending today: the newest session date first, and within one date the most
        recently logged entry first. A date can hold more than one session, such as
        a morning surf and evening weights: tell their entries apart by session_id,
        or else by what the note says. Entries are never changed: when the owner
        corrects something, a newer entry for the same session says so, and it wins
        where the two disagree; the rest of the older entry stands, unless a newer
        note withdraws it. Each entry gives:
        - date: the session's local date, YYYY-MM-DD;
        - effort: how hard it felt to the owner, 1 (very easy) to 10 (all-out), or
          null when they gave no rating;
        - note: their words, perhaps starting with which session it is, or null;
        - video_url: a workout video they followed, or null;
        - session_id: the session's id as recent_sessions gave it, or null. An id
          can change when the data is re-imported: when recent_sessions has no
          session with that id, match the entry to a session by date;
        - logged_utc: when the entry was logged, in UTC.
        """
        last_day = today()
        first_day = last_day - timedelta(days=days - 1)
        with _journal_errors_in_plain_words():
            try:
                conn = journal.connect_read_only(journal_path)
            except FileNotFoundError:
                return {"entries": []}  # no journal yet: nothing was ever logged
            with closing(conn):
                entries = journal.entries_between(conn, first_day, last_day)
        return {"entries": [_entry_as_dict(entry) for entry in entries]}

    return server


@contextmanager
def _errors_in_plain_words() -> Generator[None, None, None]:
    """Turn any failure inside the block into one of three fixed ``ToolError``
    messages, the only error text a tool sends (see the module's rules).

    The SDK (2.3) sends Claude only a ``ToolError``'s message and logs it at INFO
    without a traceback, so the original exception never reaches either. ``from
    None`` guards the rest: it marks the original as not to be shown, so anything
    that formats the exception chain, such as a traceback, leaves it out. (It stays
    on ``__context__``.) A ``ToolError`` raised inside the block would itself become
    the "can't read" message, so tools raise none.
    """
    try:
        yield
    except FileNotFoundError:
        raise ToolError(
            "No health database yet. Ask the owner to import an export themselves; don't look for or import one for them."
        ) from None
    except SchemaVersionError:
        raise ToolError(
            "The health database was built by a different version. Ask the owner to rebuild it themselves; don't delete or import anything for them."
        ) from None
    except Exception:
        raise ToolError(
            "The health database holds something this tool can't read. Ask the owner to run the report themselves, outside this session; don't run it for them."
        ) from None


@contextmanager
def _journal_errors_in_plain_words() -> Generator[None, None, None]:
    """The journal's counterpart of ``_errors_in_plain_words``: turn any failure inside
    the block into one of three fixed ``ToolError`` messages.

    None of them tells Claude to rebuild, delete or recreate anything, unlike the
    health database's messages: the journal cannot be rebuilt from the export, so
    those remedies would lose the owner's entries. A refused entry is explained in
    ``InvalidEntryError``'s own words, the one exception text passed on: each is a
    fixed sentence that never quotes a value.
    """
    try:
        yield
    except InvalidEntryError as refusal:
        raise ToolError(f"Not logged: {refusal}") from None
    except JournalVersionError:
        raise ToolError(
            "The training journal was written by a different version of this server. Ask the owner to look at it themselves; don't delete, move or rebuild it, as nothing can restore its entries."
        ) from None
    except Exception:
        raise ToolError(
            "The training journal can't be opened or read. Ask the owner to check it themselves; don't delete, move or recreate it, as nothing can restore its entries."
        ) from None


def _entry_as_dict(entry: JournalEntry) -> dict:
    """One journal entry as the JSON Claude receives: dates as ISO text, null where the
    owner gave nothing, and the time logged to the whole second, as stored."""
    return {
        "date": entry.session_date.isoformat(),
        "effort": entry.effort,
        "note": entry.note,
        "video_url": entry.video_url,
        "session_id": entry.session_id,
        "logged_utc": entry.logged_utc.isoformat(timespec="seconds"),
    }


def _week_as_dict(week: WeekSummary) -> dict:
    """One week as the JSON Claude receives: whole minutes and kilocalories, and
    readable activity names."""
    energy = week.active_energy_kcal
    return {
        "week_start": week.week_start.isoformat(),
        "sessions": week.sessions,
        "minutes": round(week.minutes),
        "active_energy_kcal": None if energy is None else round(energy),
        "sessions_by_type": {
            activity_label(kind): count for kind, count in week.sessions_by_type.items()
        },
    }


def _session_as_dict(session: SessionSummary) -> dict:
    """One session as the JSON Claude receives: local date and time, a readable
    activity name, and whole numbers, null where a figure is unknown."""
    heart_rate = session.heart_rate
    return {
        "id": session.id,
        "date": session.local_start.date().isoformat(),
        "start_time": session.local_start.strftime("%H:%M"),
        "activity": activity_label(session.activity_type),
        "minutes": round(session.minutes),
        "active_energy_kcal": _whole_or_none(session.active_energy_kcal),
        "heart_rate": {
            "average_bpm": _whole_or_none(heart_rate.average_bpm),
            "peak_bpm": _whole_or_none(heart_rate.peak_bpm),
            "measured_recovery_bpm": _whole_or_none(heart_rate.measured_recovery_bpm),
            "apple_recovery_estimate_bpm": _whole_or_none(heart_rate.apple_recovery_estimate_bpm),
        },
    }


def _whole_or_none(figure: float | None) -> int | None:
    """``figure`` rounded to a whole number; ``None`` stays ``None`` (unknown, not 0)."""
    return None if figure is None else round(figure)


def main(argv: list[str] | None = None) -> None:
    """Parse ``--db`` (default ``data/health.sqlite``, relative to the folder the
    server is launched from) and run ``build_server(db).run()`` over stdio until the
    client closes it. The journal is ``journal.sqlite`` in the same folder. Prints
    nothing to stdout.
    """
    parser = argparse.ArgumentParser(
        prog="apple_health_mcp.server",
        description=(
            "Serve training summaries, read-only, and the training journal to an MCP"
            " client over stdio."
        ),
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/health.sqlite"),
        help=(
            "path to the SQLite database (default: data/health.sqlite); the training"
            " journal is journal.sqlite in the same folder"
        ),
    )
    args = parser.parse_args(argv)
    build_server(args.db).run()


if __name__ == "__main__":
    main()
