"""Run every manoeuvre through every applicable sim (parallel subprocesses), caching outputs under
compare/out/<mode>/<sim>/<manoeuvre>.npz (+ .cmd.npz command file, .key cache key, .log on failure).

A run is skipped when its cache key (command file + argv + adapter source) is unchanged, unless --force.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import manoeuvres as mv
from .sims import ROOT, SIMS, available, file_hash, print_params, run_adapter

OUT = Path(__file__).resolve().parent / "out"
MODES = ("matched", "native")


def adapter_source_hash(sim) -> str:
    if sim.name.startswith("ours"):
        files = sorted((ROOT / "cfsim").rglob("*.py"))
    else:
        files = [Path(sim.cmd[1]), ROOT / "refs" / "refcommon.py"]
    return file_hash(*[f for f in files if f.exists()])


def sim_params(sims, modes, log=print):
    """(mode, sim) -> params JSON from --print-params (with that mode's override). Parallel."""
    jobs = {(mode, s.name): s for mode in modes for s in sims if mode in s.modes}
    res = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        fut = {ex.submit(print_params, s, s.override_for(mode)): (mode, n) for (mode, n), s in jobs.items()}
        for f in as_completed(fut):
            key = fut[f]
            try:
                res[key] = f.result()
            except Exception as e:  # noqa: BLE001
                log(f"  ! {key[1]} ({key[0]}) --print-params failed: {str(e)[:300]}")
    return res


def _mass_g(pr: dict):
    """mass/g from --print-params JSON (top level, or nested under 'params'); fallback: research nominal."""
    def get(k, default):
        for d in (pr, pr.get("params") or {}, pr.get("nominal") or {}):
            if isinstance(d, dict) and k in d and d[k] is not None:
                v = np.asarray(d[k], float).reshape(-1)
                return float(v[0])
        return default
    return get("mass", 0.0306), get("g", 9.81)


def run_matrix(sim_names=None, man_names=None, modes=MODES, force=False, workers=16, log=print):
    mans = mv.all_manoeuvres()
    if man_names:
        mans = {k: v for k, v in mans.items() if k in man_names}
    sims = [SIMS[n] for n in (sim_names or SIMS)]
    missing = [s.name for s in sims if not available(s)]
    if missing:
        log(f"  (not available, skipped: {', '.join(missing)})")
    sims = [s for s in sims if available(s)]
    t0 = time.time()
    params = sim_params(sims, modes, log)
    log(f"  params from {len(params)} sim/mode combos in {time.time() - t0:.1f} s")
    jobs = []
    for mode in modes:
        for s in sims:
            if (mode, s.name) not in params:
                continue
            pr = params[(mode, s.name)]
            mass, g = _mass_g(pr)
            src = adapter_source_hash(s)
            ov = s.override_for(mode)
            for m in mans.values():
                if not s.applies(m, mode):
                    continue
                d = OUT / mode / s.name
                cmd_f, out_f, key_f = d / f"{m.name}.cmd.npz", d / f"{m.name}.npz", d / f"{m.name}.key"
                m.write(cmd_f, mass, g)
                key = file_hash(cmd_f, json.dumps(s.cmd), "log-substeps", json.dumps(ov, sort_keys=True), src)
                if not force and out_f.exists() and key_f.exists() and key_f.read_text() == key:
                    continue
                jobs.append((mode, s, m, cmd_f, out_f, key_f, key, ov))
    log(f"  {len(jobs)} adapter runs to do (others cached), {workers} parallel")
    status = {"ok": 0, "fail": 0, "unsupported": 0}
    fails = []
    t1 = time.time()

    def job(j):
        mode, s, m, cmd_f, out_f, key_f, key, ov = j
        if out_f.exists():
            out_f.unlink()
        rcode, so, se, wall, argv = run_adapter(s, cmd_f, out_f, ov)
        log_f = out_f.with_suffix(".log")
        if rcode == 0 and out_f.exists():
            key_f.write_text(key)
            if log_f.exists():
                log_f.unlink()
            return "ok", j, wall, ""
        log_f.write_text(" ".join(argv) + f"\n\nexit {rcode}\n--- stdout\n{so}\n--- stderr\n{se}")
        return ("unsupported" if rcode == 2 else "fail"), j, wall, se.strip().splitlines()[-1:] if se else ""

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(job, j) for j in jobs]):
            st, j, wall, err = f.result()
            status[st] += 1
            if st != "ok":
                fails.append((j[0], j[1].name, j[2].name, st, err))
    log(f"  runs: {status} in {time.time() - t1:.1f} s")
    for f in fails:
        log(f"  ! {f}")
    (OUT).mkdir(parents=True, exist_ok=True)
    pf = OUT / "params.json"
    allp = json.loads(pf.read_text()) if pf.exists() else {}
    allp.update({f"{k[0]}/{k[1]}": v for k, v in params.items()})
    pf.write_text(json.dumps(allp, indent=1, default=str))
    return params, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="*")
    ap.add_argument("--manoeuvres", nargs="*")
    ap.add_argument("--mode", choices=["matched", "native", "both"], default="both")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    modes = MODES if a.mode == "both" else (a.mode,)
    run_matrix(a.sims, a.manoeuvres, modes, a.force, a.workers)


if __name__ == "__main__":
    main()
