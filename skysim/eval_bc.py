#!/usr/bin/env python3
"""Closed-loop comparison of any set of pilots, side by side, on identical flights (same seed) per scenario.

Pilots: 'autopilot', named networks 'bc_v1' (models/bc_mlp.pt, 19 inputs), 'bc_gps' (models/bc_gps.pt),
'bc_dagger' (models/bc_dagger.pt), 'bc_stack' / 'bc_gru' (memory models, models/bc_stack.pt / bc_gru.pt),
'bc' (= best available), or any checkpoint path (MLP / stacked / GRU; label = file name).

    .venv/bin/python eval_bc.py                                   # autopilot + every trained model, 128/scen., seed 0
    .venv/bin/python eval_bc.py -p autopilot -p bc_v1 -p bc_gps   # chosen pilots
    .venv/bin/python eval_bc.py -p models/dagger/round1.pt --seed 0 --seed 2026 --scenario calm_standard
    .venv/bin/python eval_bc.py --json results.json               # also dump the per-scenario numbers
    .venv/bin/python eval_bc.py -p autopilot -p bc_dagger -p bc_stack -p bc_gru --seed 0 --seed 2026 \
        --ref bc_dagger --cost --offline                          # memory models vs DAgger MLP (+ R2, latency)

Reported per pilot: success % per scenario + mean over scenarios, mean out-of-bounds / timeout / crashed %,
median |height miss| at the closest 3-D approach (all flights, pooled), and the share of FAILED flights
that came within 50 m of the marker (near misses). With several --seed values every number is pooled over
the seeds (n flights per scenario per seed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from skysim.bc_eval import compare, offline_r2, paired_diff, policy_cost, summarize
from skysim.bc_policy import MODELS, available_models
from skysim.scenarios import SCENARIOS

LABELS = {"autopilot": "autopilot", "bc_v1": "BC (v1)", "bc_gps": "BC+GPS", "bc_dagger": "DAgger",
          "bc_stack": "stack+DAgger", "bc_gru": "GRU+DAgger", "bc": "bc (best)"}


def label(p: str) -> str:
    return LABELS.get(p) or os.path.splitext(os.path.basename(p))[0]


def _mark(d: float, se: float) -> str:
    return "**" if abs(d) > 3 * se else ("*" if abs(d) > 2 * se else "")


def table(res: dict, policies, names, seeds, ref: str | None = None) -> str:
    """res: {seed: {policy: {scenario: result}}} -> printable table. With ``ref`` every other pilot's cell
    gets a paired-difference marker vs ref on the same flights: * |diff| > 2 SE, ** > 3 SE."""
    w = max(10, max(len(label(p)) for p in policies) + 3)
    lines = [f"{'scenario':<18}" + "".join(f"{label(p):>{w - 2}}  " for p in policies)]
    lines.append("-" * len(lines[0]))
    per = {p: [] for p in policies}
    for s in names:
        row = f"{s:<18}"
        for p in policies:
            sm = summarize([res[sd][p][s] for sd in seeds])
            per[p].append(sm)
            mk = ""
            if ref and p != ref:
                mk = _mark(*paired_diff([res[sd][p][s] for sd in seeds], [res[sd][ref][s] for sd in seeds]))
            row += f"{sm['success_pct']:>{w - 2}.1f}{mk:<2}"
        lines.append(row)
    lines.append("-" * len(lines[0]))
    pooled = {p: summarize([res[sd][p][s] for sd in seeds for s in names]) for p in policies}
    mean = lambda p, k: float(np.mean([m[k] for m in per[p]]))  # noqa: E731
    if ref:
        row = f"{'mean (paired)':<18}"
        for p in policies:
            a = [res[sd][p][s] for sd in seeds for s in names]
            b = [res[sd][ref][s] for sd in seeds for s in names]
            row += f"{mean(p, 'success_pct'):>{w - 2}.1f}{(_mark(*paired_diff(a, b)) if p != ref else ''):<2}"
        lines.append(row)
    if len(seeds) > 1:
        for sd in seeds:
            lines.append(f"{'mean s' + str(sd):<18}" + "".join(
                f"{np.mean([summarize([res[sd][p][s]])['success_pct'] for s in names]):>{w - 2}.1f}  " for p in policies))
    for k, nm in (("success_pct", "mean success %"), ("out_of_bounds_pct", "mean out-bnds %"),
                  ("timeout_pct", "mean timeout %"), ("crashed_pct", "mean crashed %")):
        lines.append(f"{nm:<18}" + "".join(f"{mean(p, k):>{w - 2}.1f}  " for p in policies))
    lines.append(f"{'med |dz| m (all)':<18}" + "".join(f"{pooled[p]['median_abs_dz_m']:>{w - 2}.2f}  " for p in policies))
    lines.append(f"{'med |dz| m (calm)':<18}" + "".join(
        f"{summarize([res[sd][p]['calm_standard'] for sd in seeds])['median_abs_dz_m']:>{w - 2}.2f}  "
        if "calm_standard" in names else f"{'-':>{w - 2}}  " for p in policies))
    lines.append(f"{'near-miss fails %':<18}" + "".join(
        f"{pooled[p]['near_miss_share_pct']:>{w - 2}.1f}  " if pooled[p]["near_miss_share_pct"] is not None
        else f"{'-':>{w - 2}}  " for p in policies))
    lines.append(f"{'failed flights':<18}" + "".join(f"{pooled[p]['n_fail']:>{w - 2}d}  " for p in policies))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--policy", action="append",
                    help="pilot name or checkpoint path (repeatable; default: autopilot + every trained model)")
    ap.add_argument("-n", "--n", type=int, default=128, help="flights per scenario per seed (default 128)")
    ap.add_argument("--seed", type=int, action="append", help="evaluation seed (repeatable; default 0)")
    ap.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: #cpu - 2)")
    ap.add_argument("--json", default=None, help="write per-policy/per-scenario summaries to this file")
    ap.add_argument("--ref", default=None, help="mark per-scenario differences vs this pilot (paired, same flights)")
    ap.add_argument("--offline", action="store_true",
                    help="also report held-out imitation R^2 (expert states / the network's own states)")
    ap.add_argument("--cost", action="store_true", help="also report params, FLOPs/step and act() latency")
    ap.add_argument("--no-closed-loop", action="store_true", help="skip the closed-loop table")
    ap.add_argument("--model", default=None, help=argparse.SUPPRESS)   # backwards compat: = -p autopilot -p MODEL
    args = ap.parse_args(argv)
    if args.policy:
        policies = args.policy
    elif args.model:
        policies = ["autopilot", args.model]
    else:
        policies = ["autopilot"] + available_models()
    for p in policies:
        if p != "autopilot" and p not in MODELS and p != "bc" and not os.path.exists(p):
            ap.error(f"unknown pilot / missing checkpoint: {p}")
    names = args.scenario or list(SCENARIOS)
    seeds = args.seed or [0]
    print(f"closed-loop success %: {args.n} flights per scenario, seed(s) {seeds}; identical initial conditions /"
          f" weather for every pilot\n" + "\n".join(f"  {label(p):<12} = {MODELS.get(p, p)}" for p in policies)
          + "\n", flush=True)
    t0 = time.perf_counter()
    out_json = {}
    if args.cost:
        print(f"{'pilot':<14}{'params':>9}{'FLOPs/step':>12}{'state floats':>14}{'ms/call N=1':>13}{'ms/call N=256':>15}")
        for p in policies:
            c = policy_cost(p)
            out_json.setdefault("_cost", {})[label(p)] = c
            print(f"{label(p):<14}{c.get('params', 0):>9,d}{c.get('flops_per_step', 0):>12,d}"
                  f"{c.get('state_floats', 0):>14,d}{c['ms_per_call_n1']:>13.3f}{c['ms_per_call_n256']:>15.3f}")
        print("(FLOPs = 2 x multiply-adds per 50 Hz control step, GRU averaged over its update rate; latency = one "
              "batched act() call incl. to_vector, NumPy on this CPU)\n", flush=True)
    if args.offline:
        nets = [p for p in policies if p != "autopilot"]
        r2 = offline_r2(nets, names, workers=args.workers)
        out_json["_offline_r2"] = {label(p): v for p, v in r2.items()}
        print(f"{'held-out R2':<14}{'expert: bank':>13}{'n':>7}{'thr':>7}{'own: bank':>11}{'n':>7}{'thr':>7}")
        for p in nets:
            e, o = r2[p]["expert"], r2[p]["on_policy"]
            print(f"{label(p):<14}{e[0]:>13.3f}{e[1]:>7.3f}{e[2]:>7.3f}{o[0]:>11.3f}{o[1]:>7.3f}{o[2]:>7.3f}")
        print("(expert = fresh autopilot flights, previous action teacher-forced; own = the network's own fresh "
              "rollouts labelled by the shadow autopilot; 32 envs x 60 s per scenario)\n", flush=True)
    if args.no_closed_loop:
        if args.json:
            with open(args.json, "w") as f:
                json.dump(out_json, f, indent=1)
        return 0
    res = {sd: compare(policies, names, n=args.n, seed=sd, workers=args.workers) for sd in seeds}
    print(table(res, policies, names, seeds, ref=args.ref))
    print(f"\nmed |dz| = median |true height - marker height| at the closest 3-D approach (all flights pooled; the"
          f" marker is a 10 m sphere).\nnear-miss fails = % of failed flights whose closest approach was < 50 m."
          + (f"\n* / ** = differs from {label(args.ref)} by > 2 / > 3 standard errors (paired over the same flights)"
             if args.ref else "") + f"  total {time.perf_counter() - t0:.1f}s")
    if args.json:
        out = {label(p): {s: summarize([res[sd][p][s] for sd in seeds]) for s in names} for p in policies}
        out.update(out_json)
        for p in policies:
            out[label(p)]["_pooled"] = summarize([res[sd][p][s] for sd in seeds for s in names])
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
