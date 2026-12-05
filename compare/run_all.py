"""Single entry point: (re)generate command files, run all sims (cached), compute metrics, write the report.

    /Users/ezo/cfsim/.venv/bin/python -m compare.run_all [--sims ...] [--manoeuvres ...] [--mode matched|native|both]
                                                         [--force] [--no-plots] [--workers 16]

--sims/--manoeuvres/--mode restrict what is (re)run; the report always covers every cached result.
"""
from __future__ import annotations

import argparse
import time

from . import report
from .run import MODES, run_matrix
from .sims import SIMS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", nargs="*", choices=list(SIMS))
    ap.add_argument("--manoeuvres", nargs="*")
    ap.add_argument("--mode", choices=["matched", "native", "both"], default="both")
    ap.add_argument("--force", action="store_true", help="ignore the cache and re-run")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    modes = MODES if a.mode == "both" else (a.mode,)
    print(f"[run] modes={modes} sims={a.sims or 'all'} manoeuvres={a.manoeuvres or 'all'}")
    run_matrix(a.sims, a.manoeuvres, modes, a.force, a.workers)
    t1 = time.time()
    print(f"[report] metrics + plots + docs/validation.md")
    report.main(MODES, t_start=t0, plots=not a.no_plots, workers=a.workers)
    wall = time.time() - t0
    vm = report.DOCS / "validation.md"
    print(f"done in {wall:.1f} s wall-clock (runs {t1 - t0:.1f} s, report {time.time() - t1:.1f} s) -> {vm}")


if __name__ == "__main__":
    main()
