#!/usr/bin/env python3
"""Batch-evaluate the classical autopilot (or the behaviour-cloned MLP) in every scenario; print an outcome table.

    .venv/bin/python demo.py                       # all scenarios, 256 flights each, seed 0
    .venv/bin/python demo.py -n 512 --seed 3
    .venv/bin/python demo.py --scenario icing_cloud --scenario storm
    .venv/bin/python demo.py --policy bc           # fly the best trained network (bc_policy.BEST_ORDER: stacked-memory DAgger first)
    .venv/bin/python demo.py --policy bc_v1        # a named network: bc_v1 (models/bc_mlp.pt), bc_gps, bc_dagger,
                                                   # bc_stack / bc_gru (memory models)
    .venv/bin/python demo.py --policy bc:path/to/model.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from skysim.env import batch_evaluate
from skysim.scenarios import SCENARIOS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--n", type=int, default=256, help="flights per scenario (default 256)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scenario", action="append", choices=sorted(SCENARIOS),
                    help="scenario to run (repeatable; default: all)")
    ap.add_argument("--max-time", type=float, default=90.0, help="episode time limit in seconds")
    ap.add_argument("--policy", default="autopilot", metavar="{autopilot,bc,bc_v1,bc_gps,bc_dagger,bc_stack,bc_gru,bc:PATH}",
                    help="pilot: classical autopilot (default), 'bc' = best trained network, a named network, "
                         "or bc:<checkpoint path>")
    args = ap.parse_args(argv)
    from skysim.env import BC_NAMES as named
    if not (args.policy == "autopilot" or args.policy in named or args.policy.startswith("bc:")):
        ap.error(f"--policy must be 'autopilot', {', '.join(repr(n) for n in named)} or 'bc:<path>'")
    if args.policy == "autopilot":
        pilot = "autopilot"
    else:
        from skysim.bc_policy import resolve_model
        path = resolve_model(args.policy[3:] if args.policy.startswith("bc:") else args.policy)
        pilot = f"network ({args.policy} = {os.path.relpath(path)})"
    names = args.scenario or list(SCENARIOS)

    hdr = (f"{'scenario':<17} {'success':>8} {'crashed':>8} {'out-bnds':>8} {'timeout':>8} {'stalled':>8} "
           f"{'t_marker':>8}  top failure reason")
    print(f"SkySim {pilot} evaluation: {args.n} flights per scenario, seed {args.seed}, "
          f"{args.max_time:.0f} s limit\n")
    print(hdr)
    print("-" * len(hdr) + "-" * 24)
    t_all = time.perf_counter()
    for name in names:
        t0 = time.perf_counter()
        r = batch_evaluate(name, n=args.n, seed=args.seed, max_time_s=args.max_time, policy=args.policy)
        tm = r["mean_time_to_marker_s"]
        top = r["top_failure_reason"]
        top_s = f"{top} ({r['failure_reasons'][top]})" if top else "-"
        print(f"{name:<17} {r['success_pct']:7.1f}% {r['crashed_pct']:7.1f}% {r['out_of_bounds_pct']:7.1f}% "
              f"{r['timeout_pct']:7.1f}% {r['stall_pct']:7.1f}% {('%6.1f s' % tm) if tm is not None else '     - ':>8}"
              f"  {top_s}   [{time.perf_counter() - t0:.1f}s]", flush=True)
    print(f"\nstalled = % of flights with at least one stall (most recover).  "
          f"t_marker = mean time to reach the marker.  total {time.perf_counter() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
