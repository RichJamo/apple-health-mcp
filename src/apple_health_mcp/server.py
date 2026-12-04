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
from collections.abc import Callable
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from apple_health_mcp.analyze import WeekSummary, pad_to_week_of, weekly_summary_from_db
from apple_health_mcp.db import SchemaVersionError, connect_read_only
from apple_health_mcp.report import activity_label

# How far back weekly_training may look, in weeks: about ten years.
MAX_WEEKS = 520
DEFAULT_WEEKS = 12


def build_server(db_path: Path, *, today: Callable[[], date] = date.today) -> MCPServer:
    """An ``MCPServer`` named "apple-health" with exactly one tool, ``weekly_training``.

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
      and may have a shell: the remedy for one deletes the database, and the report
      can print a workout's id or the weekly table into the conversation.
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
        try:
            with closing(connect_read_only(db_path)) as conn:
                summary = weekly_summary_from_db(conn)
            shown = pad_to_week_of(summary, today())[-weeks:]
            return {"weeks": [_week_as_dict(week) for week in shown]}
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

    return server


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
