"""The read-only MCP server: how Claude Code asks about your training.

Rich implements this module against ``tests/test_server.py``. This stub holds the
contract; delete each ``NotImplementedError`` line once its body is written.

How it runs: Claude Code launches ``python -m apple_health_mcp.server`` as a child
process when a session starts, talks to it over stdin and stdout, and stops it when
the session ends. Register it once with::

    claude mcp add apple-health -- uv run --directory ~/GitHub/apple-health-mcp \\
        python -m apple_health_mcp.server

Built with the MCP SDK 2.x (``mcp.server.mcpserver.MCPServer``; it was called
``FastMCP`` in 1.x). A tool is a plain Python function registered with
``@server.tool(...)``: its name, docstring and typed arguments become what Claude
reads, and what it returns is sent back as JSON.

Rules every tool here follows (the tests check each one):
- **Read-only.** Each call opens ``db.connect_read_only(db_path)`` and closes it
  before returning. Nothing is held between calls: the process lives for the whole
  session, and a database re-imported meanwhile must be read afresh.
- **Only query results leave.** A tool returns derived figures, never raw readings.
- **Errors are this module's own words.** A tool catches every exception and
  raises ``ToolError`` (``mcp.server.mcpserver.exceptions``) with one of a few
  fixed, plain messages. It never passes on an exception's text, a database row id
  or a file path: whatever a tool says goes to the AI, and the SDK also writes an
  unexpected exception's full traceback to the log.
- **Nothing on stdout.** stdout carries the protocol; one stray ``print`` corrupts
  it. Anything for a person goes to stderr.

Public API:
- ``build_server(db_path, *, today=date.today)`` -> the ``MCPServer``, its tools bound
  to ``db_path``. ``today`` is there so tests can fix the date.
- ``main(argv=None)``                          -> parse ``--db`` and run over stdio
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

from mcp.server.mcpserver import MCPServer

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
      - for one built by another version, says to delete it and import again
        ("different version");
      - for anything else (an unreadable stored value, a broken file), says the
        database holds something the tool can't read, and to run the report in a
        terminal to see the details ("can't read").
    """
    raise NotImplementedError("Phase 2: implement against tests/test_server.py")


def main(argv: list[str] | None = None) -> None:
    """Parse ``--db`` (default ``data/health.sqlite``, relative to the folder the
    server is launched from) and run ``build_server(db).run()`` over stdio until the
    client closes it. Prints nothing to stdout.
    """
    raise NotImplementedError("Phase 2: implement against tests/test_server.py")


if __name__ == "__main__":
    main()
