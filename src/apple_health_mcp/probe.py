"""Measure what a full import costs: wall time and peak memory.

The parser claims its memory stays flat however large the export is, because it frees
each element as it goes (see ``parse.py``). The unit tests run on a tiny fixture, which
proves the import is correct, not that it is cheap. Run this on a real export, outside
CI, to check the claim:

    uv run python -m apple_health_mcp.probe exports/apple_health_export/export.xml

It imports into a fresh database in a temporary folder that is deleted afterwards, so
it never touches ``data/health.sqlite``. It prints sizes, counts and timings only, no
health data. The last recorded run is in the README ("What works today").
"""

from __future__ import annotations

import argparse
import resource
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from apple_health_mcp.ingest import import_export, import_samples


@dataclass(frozen=True)
class ImportCost:
    """What one full import cost. ``peak_memory_bytes`` is the whole process's peak."""

    export_bytes: int
    workouts: int
    heart_rate_samples: int
    seconds: float
    peak_memory_bytes: int


def _peak_memory_bytes() -> int:
    """This process's peak resident memory since it started, in bytes.

    ``ru_maxrss`` is in bytes on macOS but in kibibytes on Linux.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def measure_import(export_path: Path) -> ImportCost:
    """Import ``export_path`` the way ``ingest`` does, into a throwaway database.

    - Precondition: ``export_path`` is a readable, whole Apple Health ``export.xml``.
    - Postcondition: no database file is left behind.
    - The peak memory is the process's peak since it started, so it includes the
      interpreter and anything that ran before. Run it in a fresh process, as
      ``main`` does, for a figure that is the import's own.
    """
    with tempfile.TemporaryDirectory() as folder:
        db_path = Path(folder) / "probe.sqlite"
        started = time.perf_counter()
        _, workouts_seen = import_export(export_path, db_path)
        _, samples_kept, _ = import_samples(export_path, db_path)
        seconds = time.perf_counter() - started
    return ImportCost(
        export_bytes=export_path.stat().st_size,
        workouts=workouts_seen,
        heart_rate_samples=samples_kept,
        seconds=seconds,
        peak_memory_bytes=_peak_memory_bytes(),
    )


def main(argv: list[str] | None = None) -> int:
    """Run one measured import and print its cost, one figure per line."""
    parser = argparse.ArgumentParser(
        prog="apple_health_mcp.probe",
        description="Measure the time and peak memory of a full import, without keeping it.",
    )
    parser.add_argument("export", type=Path, help="path to the export.xml file")
    args = parser.parse_args(argv)

    cost = measure_import(args.export)
    print(f"export size:        {cost.export_bytes / 1e9:.2f} GB")
    print(f"workouts:           {cost.workouts}")
    print(f"heart-rate samples: {cost.heart_rate_samples}")
    print(f"wall time:          {cost.seconds:.1f} s")
    print(f"peak memory:        {cost.peak_memory_bytes / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
