"""Tests for ``analyze.recent_sessions_from_db``: the session feed. The spec Rich
implements against.

The data is tests/fixtures/recent_sessions_export.xml (synthetic): seven workout
records making six sessions around "today", Wednesday 25 March 2026. Its comments say
which window each session falls in, and why. Dates are passed in, so no test depends
on the day it runs.
"""

from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

from apple_health_mcp.analyze import HeartRateSummary, recent_sessions_from_db
from apple_health_mcp.db import connect_read_only
from apple_health_mcp.ingest import import_export, import_samples

FIXTURE = Path(__file__).parent / "fixtures" / "recent_sessions_export.xml"
TODAY = date(2026, 3, 25)

# Each fixture session as (activity, local start), as _starts gives it.
RUN_TODAY = ("Running", "2026-03-25T06:00:00+02:00")
YOGA_AFTER_MIDNIGHT = ("Yoga", "2026-03-19T00:30:00+02:00")
WALK_IN_NEW_YORK = ("Walking", "2026-03-18T21:00:00-04:00")
HIIT_BEFORE_MIDNIGHT = ("HighIntensityIntervalTraining", "2026-03-18T23:30:00+02:00")


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "health.sqlite"
    import_export(FIXTURE, path)
    import_samples(FIXTURE, path)
    return path


@pytest.fixture
def conn(db):
    with closing(connect_read_only(db)) as connection:
        yield connection


def _starts(sessions) -> list[tuple[str, str]]:
    """Each session as (activity without Apple's prefix, local start with its offset)."""
    return [
        (s.activity_type.removeprefix("HKWorkoutActivityType"), s.local_start.isoformat())
        for s in sessions
    ]


def test_a_week_is_seven_local_dates_ending_today(conn):
    """19 to 25 March, by each session's local date. The yoga at 00:30 on the 19th
    in Johannesburg is in, though it was the 18th in UTC; the New York walk at 21:00
    on the 18th is out, though it was the 19th in UTC. The HIIT late on the 18th is
    the day before, and tomorrow's run is after today: both out."""
    sessions = recent_sessions_from_db(conn, today=TODAY, days=7)

    assert _starts(sessions) == [RUN_TODAY, YOGA_AFTER_MIDNIGHT]


def test_sessions_come_newest_first_by_the_moment_they_started(conn):
    """Two weeks takes in the 18th too. The New York walk started at 01:00 UTC on the
    19th, after the yoga (22:30 UTC on the 18th), so it comes first, although its
    local date is the earlier one. The Surfing session on 1 March is outside."""
    sessions = recent_sessions_from_db(conn, today=TODAY, days=14)

    assert _starts(sessions) == [
        RUN_TODAY,
        WALK_IN_NEW_YORK,
        YOGA_AFTER_MIDNIGHT,
        HIIT_BEFORE_MIDNIGHT,
    ]


def test_one_day_is_today_only(conn):
    assert _starts(recent_sessions_from_db(conn, today=TODAY, days=1)) == [RUN_TODAY]


def test_a_session_recorded_twice_appears_once_as_the_watch_record(db, conn):
    """The Watch and an app both recorded today's run. Only the Watch's record shows,
    so its id is the one a journal entry would name."""
    with closing(connect_read_only(db)) as check:
        (watch_id,) = check.execute(
            "SELECT id FROM workouts WHERE source_name = 'Test Watch'"
            " AND start_utc = '2026-03-25T04:00:00+00:00'"
        ).fetchone()

    (session,) = recent_sessions_from_db(conn, today=TODAY, days=1)

    assert session.id == watch_id


def test_a_session_carries_its_own_figures(conn):
    """Duration, energy and heart rate are the session's own: Apple's average and
    peak, the drop from that peak to the reading one minute after the end
    (175 - 135), and Apple's recovery estimate."""
    (session,) = recent_sessions_from_db(conn, today=TODAY, days=1)

    assert session.local_start.isoformat() == "2026-03-25T06:00:00+02:00"
    assert session.minutes == 30.0
    assert session.active_energy_kcal == 300.4
    assert session.heart_rate == HeartRateSummary(
        average_bpm=140.4,
        peak_bpm=175.0,
        measured_recovery_bpm=40.0,
        apple_recovery_estimate_bpm=25.4,
    )


def test_missing_figures_are_none_not_zero(conn):
    """The yoga session has no energy figure and no heart rate at all. None says
    "not known"; 0 would read as a real figure."""
    sessions = recent_sessions_from_db(conn, today=TODAY, days=7)
    yoga = sessions[_starts(sessions).index(YOGA_AFTER_MIDNIGHT)]

    assert yoga.minutes == 20.0
    assert yoga.active_energy_kcal is None
    assert yoga.heart_rate == HeartRateSummary(None, None, None, None)


def test_a_window_with_no_sessions_gives_an_empty_list(conn):
    assert recent_sessions_from_db(conn, today=date(2026, 4, 30), days=7) == []


@pytest.mark.parametrize("days", [0, -1])
def test_fewer_than_one_day_is_refused(conn, days):
    """An empty list would read as "no training", so a meaningless window is an
    error instead."""
    with pytest.raises(ValueError):
        recent_sessions_from_db(conn, today=TODAY, days=days)
