# CLAUDE.md — apple-health-mcp

## What this is
Local-first Apple Health integration for AI agents via MCP. Python + SQLite now;
a Swift/HealthKit iOS collector later. A learning pilot for one user, Rich: not a
product for other people yet.

## Priority: a learning pilot
Learning comes first: Rich is here to learn MCP (what a server can do, how a
client connects, how the code makes it work) and Python back-end work. Moving
fast comes second. Spend effort on teaching those, and on getting things
working, not on hardening. Teach as we build; Rich writes the parts he picks
(see the learning-platform memory).

The data is Rich's own Watch and iPhone record, and he is relaxed about it: using
it in sessions and sending query results to Claude is fine, and a leak would not
matter much. Two things still hold. Tests use synthetic data only, so they are
repeatable and anyone can run them. Secrets (keys, tokens) never go into git.
Other hardening (hostile input, defence in depth, edge cases one user won't meet)
is listed as a known gap in the PR, not fixed, unless Rich asks. When Rich asks
for a change that a rule below forbids, rewrite the rule in the same PR rather
than refusing.

If the project is ever offered to other people, review it for hardening first.

Otherwise: correctness > clarity > efficiency. Minimal diffs, minimal
dependencies; preserve behaviour unless asked.

## Data defaults
- The export and the database stay out of git (already in .gitignore): they are
  large, and nothing needs them there.
- Import only what a feature needs. The `Me` block (date of birth, sex, blood
  type), export_cda.xml (clinical) and workout-routes (GPS) stay out unless a
  task needs them.
- Tests use synthetic fixtures only.

## How rules are enforced (ported from audit-toolkit)
A rule written only in prose is a suggestion. A rule that must not bend and would
fail silently belongs outside the model — a test, a CI check, or a hook.
- The test suite is the spec. CI (`.github/workflows/ci.yml`) runs it with ruff on
  every PR, and branch protection on main requires it to pass, so a red suite blocks merge.
- Don't weaken or delete a test to make code pass. If a test must change, the
  commit says why. If this recurs, it becomes a guard, not another line here.
- Don't claim a check passed unless it ran; if a tool is missing, fall back and say so.
- A green unit test on a tiny fixture proves correctness, not cost. Validate
  memory/time on the real export before trusting a streaming path.

## Architecture (detail in docs/architecture.md)
- Phase 1 (done): export.xml → streaming parser → SQLite → analysis/report.
- Phase 2 (now): SQLite → MCP server → Claude Code. It reads Apple's data
  read-only and keeps a training journal, with the details of any YouTube workout
  video logged, directly or through a Tiff x Dan workout page (looked up via the
  YouTube Data API; the key is in a gitignored `.env`, passed to the server by
  `uv run --env-file`).
- Later: HealthKit iOS collector.
- Data model: `workouts` + `samples` (raw-ish, rebuilt from the export);
  `ingestions` (provenance) is planned, not built. Import is idempotent. The training journal
  (`journal.py`), entered by hand, lives in its own file, `data/journal.sqlite`,
  so rebuilding the health database never erases it.
- Data facts (HealthKit Export v14): active energy comes from a `WorkoutStatistics`
  child (type=ActiveEnergyBurned, sum), not a Workout attribute; per-workout HR is
  computed from HeartRate records in the workout's time window when no
  WorkoutStatistics HR exists; timestamps carry UTC offsets (store UTC + original tz).

## Conventions
- uv-managed (pyproject.toml, uv.lock committed). Runtime deps minimal
  (stdlib xml/sqlite3/urllib; MCP SDK in Phase 2); dev: pytest. src/ layout.
- Tests never reach the network: a local stand-in server or function answers in
  place of YouTube and Tiff x Dan.
- Run things via uv: `uv run pytest`, `uv run python -m ...`.
- Conventional Commits: type(scope): subject. Small, reviewable commits.
- The MCP server never changes Apple-derived data: it opens the health
  database read-only, and no tool modifies or deletes it. Its one write is the
  training journal, which is append-only: a tool may add an entry or a video's
  details, never change or delete either. Nothing may tell Claude to delete or rebuild the journal.
- The global ~/.claude/CLAUDE.md still applies (Design by Contract, F.I.R.S.T.
  tests, meaningful names, "where a lesson goes").
