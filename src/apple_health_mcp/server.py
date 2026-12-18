"""The read-only MCP server: how Claude Code asks about your training.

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
- **Read-only.** Each call opens ``db.connect_read_only(db_path)`` and closes it
  before returning. Nothing is held between calls: the process lives for the whole
  session, and a database re-imported meanwhile must be read afresh.
- **Only query results leave.** A tool returns derived figures, never raw readings.
  A session's id may leave too, so Claude can refer to a session; an error never
  names one.
- **Errors are this module's own words.** A tool catches every exception and
  raises ``ToolError`` (``mcp.server.mcpserver.exceptions``) with one of a few
  fixed, plain messages. It never passes on an exception's text, a database row id
  or a file path: whatever a tool says goes to the AI, and the SDK also writes an
  unexpected exception's full traceback to the log.
- **No stray prints.** stdout carries the protocol, so a ``print`` before ``run()``
  corrupts it. While serving, SDK 2.3 points stdout at stderr, but only below Python:
  a ``print`` inside a tool reaches stderr if flushed, larger than Python's buffer, or
  run under ``PYTHONUNBUFFERED``; otherwise it waits in that buffer and lands among
  the protocol messages when the server exits. stderr is no
  safer, as the client may keep it in its logs. So print nothing, and no health
  figure to either stream.

Public API:
- ``build_server(db_path, *, today=date.today)`` -> the ``MCPServer``, its tools bound
  to ``db_path``. ``today`` is there so tests can fix the date.
- ``main(argv=None)``                          -> parse ``--db`` and run over stdio
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from apple_health_mcp.analyze import (
    SessionSummary,
    WeekSummary,
    pad_to_week_of,
    recent_sessions_from_db,
    weekly_summary_from_db,
)
from apple_health_mcp.db import SchemaVersionError, connect_read_only
from apple_health_mcp.report import activity_label

# How far back weekly_training may look, in weeks: about ten years.
MAX_WEEKS = 520
DEFAULT_WEEKS = 12

# How far back recent_sessions may look, in days: a year, about 200 sessions at four
# a week. Every call reads all workouts anyway (365 days took under half a second on
# the real database, 2026-12-18), so the cap mainly bounds the size of the reply.
MAX_DAYS = 365
DEFAULT_DAYS = 14


def build_server(db_path: Path, *, today: Callable[[], date] = date.today) -> MCPServer:
    """An ``MCPServer`` named "apple-health" with two read-only tools,
    ``weekly_training`` and ``recent_sessions``.

    Building it opens nothing; ``db_path`` need not exist yet (a call then reports
    that there is no database).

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
      number. ``id`` is the workout's id, a hash rather than a figure: it lets a
      later training journal name the session. ``{"sessions": []}`` when none.
    - On failure, raises ``ToolError`` with the same three messages as
      ``weekly_training``, in the same cases. A heart-rate reading stored as a
      value that is not a number counts as an unreadable value ("can't read").
    """
    server = MCPServer("apple-health")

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
    client closes it. Prints nothing to stdout.
    """
    parser = argparse.ArgumentParser(
        prog="apple_health_mcp.server",
        description="Serve training summaries to an MCP client over stdio, read-only.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/health.sqlite"),
        help="path to the SQLite database (default: data/health.sqlite)",
    )
    args = parser.parse_args(argv)
    build_server(args.db).run()


if __name__ == "__main__":
    main()
