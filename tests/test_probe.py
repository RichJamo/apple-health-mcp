"""Tests for the import-cost probe (``apple_health_mcp.probe``).

The probe's real use is on a multi-gigabyte export, outside CI. These tests run it on
the shared synthetic fixture (tests/fixtures/sample_export.xml: three workouts, three
heart-rate readings inside their windows) to pin that it imports everything, measures
something real, and leaves no database behind.
"""

from __future__ import annotations

from pathlib import Path

from apple_health_mcp.probe import main, measure_import

FIXTURE = Path(__file__).parent / "fixtures" / "sample_export.xml"


def test_probe_imports_the_whole_fixture():
    """The probe runs both halves of the import: all workouts and all kept readings."""
    cost = measure_import(FIXTURE)

    assert cost.workouts == 3
    assert cost.heart_rate_samples == 3
    assert cost.export_bytes == FIXTURE.stat().st_size


def test_probe_reports_real_time_and_memory():
    """A running Python process uses megabytes, so a figure under 1 MB means the
    platform's unit for peak memory was read wrongly (kibibytes taken as bytes)."""
    cost = measure_import(FIXTURE)

    assert cost.seconds > 0
    assert cost.peak_memory_bytes > 1_000_000


def test_probe_leaves_no_database_behind(tmp_path, monkeypatch, capsys):
    """It imports into a throwaway database: nothing is written where it runs, so it
    can never touch data/health.sqlite."""
    monkeypatch.chdir(tmp_path)

    assert main([str(FIXTURE)]) == 0

    assert list(tmp_path.iterdir()) == []
    assert "workouts:           3" in capsys.readouterr().out
