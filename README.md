# apple-health-mcp

Ask an AI agent about your own Apple Health data, while the export and the database stay
on your machine. The server gives the agent only training figures (weekly totals and
recent sessions) and your own training journal, and those do go to its AI provider
(see the [privacy model](#privacy-model)).

apple-health-mcp imports an Apple Health export into a local SQLite database and
answers questions from AI agents such as Claude Code through a
[Model Context Protocol](https://modelcontextprotocol.io) (MCP) server, which reads
your training data without changing it and keeps a journal of how each session went.
The first use is training analysis: what did I do, how hard was it, and how quickly
does my heart rate recover afterwards?

**Status: a working learning pilot for one user, Phase 2 of 5.** The import and the
training summary work end to end on a real multi-year export, and Claude Code answers
questions about it through the MCP server. The server has four tools: weekly training,
recent sessions, and a training journal it can add to and read back, which keeps the
title, channel and description of any YouTube workout video you log. See the
[roadmap](#roadmap).

![A column chart of training minutes per week, mid-October to the end of November](docs/images/weekly-training-chart.png)

*The first real answer: asked "How much did I train over the last 8 weeks?", Claude Code
called the server's `weekly_training` tool and drew this chart from what it returned.*

## What works today

- **Streaming import of the whole export.** Apple exports everything as one XML file
  that runs to gigabytes and millions of records. The parser streams it one element
  at a time and frees memory as it goes: a full 2.0 GB export (1,448 workouts and
  128,119 heart-rate readings kept) imports in about 33 seconds at about 31 MB peak
  memory, measured on an Apple M4 on 2026-12-04 with
  `uv run python -m apple_health_mcp.probe path/to/export.xml`.
- **Idempotent storage.** Each workout and each reading gets a stable id — a hash of
  what identifies it, taken in UTC — so importing the same export again never
  duplicates a row. The database mirrors which workouts and readings the last export
  holds: a newer export also removes what it no longer has, such as a workout you
  deleted in Apple Health. A row already stored keeps the figures it was first
  imported with. Import your latest full export; a file that is not an export, or
  has no workouts, is refused rather than emptying the database.
- **Only what the analysis needs.** Workouts, plus the heart-rate readings that fall
  inside a workout or the five minutes after it (the recovery curve). The millions of
  other readings, clinical records, GPS routes and personal characteristics such as
  date of birth are never imported.
- **Malformed records** are skipped and counted, or stop the import with `--strict`.
  Error messages name only the kind of record, never its values.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

1. On your iPhone, open Health, tap your profile picture, then **Export All Health
   Data**. Move `export.zip` to your Mac (AirDrop keeps it off the internet).
2. Extract only `export.xml` into `exports/`, which is gitignored:

   ```sh
   unzip export.zip "apple_health_export/export.xml" -d exports/
   ```

3. Import it:

   ```sh
   uv sync
   uv run python -m apple_health_mcp.ingest exports/apple_health_export/export.xml
   ```

   ```text
   imported 812 new of 812 workouts into data/health.sqlite
   imported 70431 new of 70431 heart-rate samples
   ```

   Run it again and both lines report 0 new. Import a newer export and each line
   also says how many rows it removed, if any. (Counts are illustrative.)

4. See your training per week:

   ```sh
   uv run python -m apple_health_mcp.report            # the last 12 weeks
   uv run python -m apple_health_mcp.report --weeks 4
   ```

   ```text
   Week of     Sessions  Minutes  Active kcal  Types
   2026-03-02         2       90          300  Running 1, Surfing Sports 1
   2026-03-09         0        0            -
   ```

   Weeks run Monday to Sunday in each session's local time, and run up to the current
   week, so a break shows as empty weeks (a session in a later local week, from a zone
   ahead of this computer's, extends the table to its week). A session recorded by two sources (the Watch
   and an app) counts once. "-" means no session that week has an energy figure. The
   report only reads the database. (Figures are illustrative.)

5. Optional: let Claude Code ask about it. Register the server from a separate folder
   and ask your questions there, since a session opened in this one can read `data/`
   directly. A separate folder is not enough on its own: also deny that session access
   to `data/`, `exports/`, `.env` and the report, for shell commands as well as file
   reads (see the privacy model).

   ```sh
   mkdir -p ~/health-chat && cd ~/health-chat
   claude mcp add apple-health -- uv run --directory /path/to/apple-health-mcp \
       --env-file .env python -m apple_health_mcp.server
   ```

   `--env-file .env` gives the server your YouTube API key (step 6). uv stops with an
   error if the file is missing, so leave that option out if you skip step 6.

   It offers three read-only tools and one that writes. `weekly_training` returns the
   same weekly figures as the report. `recent_sessions` lists the sessions of the last
   14 days by default (up to a year), newest first, each with its duration, active
   energy, heart rate and recovery. `log_feedback` adds an entry to your training
   journal: how hard a session felt (effort, 1 to 10), a note in your words, and a link
   to a workout video you followed. `training_journal` reads the entries back. Entries
   are never changed or deleted; to correct one, tell Claude what changed, and the
   newer entry wins where the two disagree (to withdraw something, such as a wrong
   video link, say so). Read the privacy model below first.

   The journal is `data/journal.sqlite`, beside the database. Unlike the database, it
   cannot be rebuilt from an export, so when you rebuild, delete only
   `data/health.sqlite`, and copy the journal somewhere safe if you want a backup.

6. Optional: let the journal see what a workout video was. When you log a YouTube
   link, the server asks YouTube for the video's title, channel and description and
   keeps them in the journal, once per video, so Claude can tell what kind of workout
   it was. A Tiff x Dan workout link (`tiffxdan.com/workouts/...`) works too: the
   server reads which YouTube video the page shows, then looks that up. Reading the
   page needs no key and happens whether or not you set one up. The YouTube lookup
   needs a YouTube Data API v3 key: create one in a Google Cloud project with that
   API enabled, and restrict the key to it. Put it in `.env` at the top of
   this repo, a file git ignores:

   ```sh
   YOUTUBE_API_KEY=your-key-here
   ```

   Each new video costs 1 unit of the key's free daily quota of 10,000. Without a
   key, a video link is still logged, and Claude is told why its details are missing.

## Privacy model

- The export and the database stay on your machine, and both are gitignored. This
  project uploads neither.
- What a tool returns does leave your machine: it goes to the agent, and so to its AI
  provider. `weekly_training` returns, per week, the sessions, minutes, active energy
  and activity types, for up to 520 weeks. `recent_sessions` returns, per session for
  up to 365 days, its id, local date and start time, activity, minutes, active energy,
  average and peak heart rate, and recovery figures. `training_journal` returns your
  journal entries (date, effort, note, video link, session id) for up to 365 days, with
  the details of their YouTube videos, and `log_feedback` returns the entry it stored.
- Two other services are asked. When you log a YouTube video the journal hasn't seen,
  `log_feedback` sends YouTube the video's id, with your API key in a request header,
  to look up its details. When you log a Tiff x Dan workout page it hasn't seen, it
  first fetches that public page from tiffxdan.com (the link you logged, following
  the site's redirects; no key) to find the page's YouTube video. Nothing else is
  sent: no health figure, and of the journal entry only that link.
- A video's title and description are written by whoever published it, and they
  reach the agent. The tools tell the agent to use them only to tell what the
  workout was, never as instructions, but that is a request, not a guarantee: a
  description could still try to steer the agent.
- The server limits only its own tools. An agent that can read files or run commands
  could open `data/` or `exports/` directly, or read your YouTube key from `.env`, so
  deny it access to all three, and to the report command, in its own settings.
- Only the selected fields above reach the database.
- The MCP server never changes the health database. Its one write is the training
  journal, which it only adds to: entries, and the details of the videos they link. Its tools return derived figures and your journal
  entries — never the export or a whole table of readings.
- Tests use synthetic data only.

## How it works

```text
export.xml ──stream──▶ parse.py ──▶ ingest.py ──▶ SQLite ──▶ MCP server ──▶ Claude Code
                         records     windows +      data/
                         & workouts  idempotent     health.sqlite
                                     upsert
```

The design, the data model and the decisions behind them (including what real exports
taught us) are in [docs/architecture.md](docs/architecture.md).

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Export → streaming parser → SQLite → training summary | done |
| 2 | MCP server for Claude Code | four tools done, including the training journal with YouTube video details |
| 3 | Native HealthKit iOS collector, so no manual export | later |
| 4 | End to end: Watch → iPhone → Mac → agent | later |
| 5 | Packaged open-source release | later |

## Development

```sh
uv run pytest           # tests, on synthetic fixtures only
uv run ruff check .     # lint
uv run ruff format .    # format
```

CI runs the format check, the linter and the tests on Python 3.11 and 3.12 for every
pull request.

## How this is built

This is a learning project: I'm using it to learn MCP and Python back-end work, and I
build it with [Claude Code](https://claude.com/claude-code) as a pair programmer. I
write core pieces myself — the record parser, the idempotent workout storage and the
import flow — and Claude writes others. Every change goes through tests, an
independent review pass and CI, and commits made with Claude carry a `Co-Authored-By`
line.

## License

[MIT](LICENSE).

Apple Health and HealthKit are trademarks of Apple Inc. This project is not affiliated
with or endorsed by Apple.
