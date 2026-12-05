"""Closed-loop cross-sim evaluation of runtime/ policies (plan-mlp.md step 5b, pre-registered criterion 5).

    .venv/bin/python -m compare.xsim --policy expert
    .venv/bin/python -m compare.xsim --policy models/fly/student.npz          # runs the expert too (criterion 5)
    .venv/bin/python -m compare.xsim --policy expert --sims crazyflow,gpd-dyn --mass matched

Flies the same deterministic case list (compare/xsim_cases.py: air spawn hovering at 1.0 m, 1-3 targets, 4 s each)
in every sim with the same success definition (refs/closed_loop_common.segment_metrics) and the same crash
definition (closed_loop_common.detect_crash, plus cfsim's own crash/lock terminations):
  cfsim          CFEnv default randomisation (randomize=True, extras="default", drones_on_dongle=2): the training
                 distribution; its own radio/estimator model, no extra harness delay/noise
  cfsim-nominal  CFEnv randomize=False, extras="none" (perfect estimate, no radio model) + the harness delay/noise
  crazyflow      Crazyflow 0.4.0 first_principles cf2x_P250 RK4 1 kHz, Crazyflow's MELLINGER attitude controller
  crazyflow-id   Crazyflow identified closed-loop model so_rpy_rotor_drag (optional, not in criterion 5)
  gpd-dyn        gym-pybullet-drones DYN + real firmware controllerPid C code (pycffirmware, 2021 fork)
  gpd-dmeas      gpd-dyn with the one-line derivative-on-measurement patch (current firmware pid.c; diagnostic)
  gpd-pyb        gym-pybullet-drones PYB (pybullet integrator + floor contact; optional)
--mass matched = 30.6 g (cfsim nominal) in the references, native = each reference's own drone (Crazyflow 31.8 g,
gpd 27 g); cfsim runs once (its mass is 30.6 g nominal / randomised) and is listed under both.

Success rule: the pre-registered one (plan-mlp.md): true distance <= 0.10 m on every sample of the LAST 1.0 s of the
segment (``success_pct``; since 2026-12-04, audit-ml m1, amendment A4). The harness's original "any 1-s run inside the
segment" is still reported as ``success_any_pct``. ``success_lcb95_pct`` = two-sided 95 %
Clopper-Pearson lower bound of ``success_pct`` over segments (audit-ml m2).
``--case-seed`` / ``--n-cases`` select the case list (default 64 cases, seed 20261204; the fresh audit list is
``--n-cases 128 --case-seed 777``).

Outputs compare/out/xsim/: traj_<policy>_<sim>_<mass>.npz, results.json, results.md (table + criterion 5).
Criterion 5 (do not loosen): in crazyflow AND gpd-dyn, student success >= that sim's expert success - 10 pp.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"
OUT = ROOT / "compare" / "out" / "xsim"
sys.path.insert(0, str(REFS))
import closed_loop_common as cl  # noqa: E402

from . import xsim_cases  # noqa: E402

JAX_ENV = {"XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
           "OMP_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu"}
REF_SIMS = {
    "crazyflow": ("crazyflow", [], JAX_ENV),
    "crazyflow-id": ("crazyflow", ["--dynamics", "so_rpy_rotor_drag"], JAX_ENV),
    "gpd-dyn": ("gpd", ["--physics", "dyn"], {}),
    "gpd-dmeas": ("gpd", ["--physics", "dyn", "--pid-dterm", "measurement"], {}),
    "gpd-pyb": ("gpd", ["--physics", "pyb"], {}),
}
CFSIM_SIMS = {"cfsim": dict(randomize=True, extras="default", harness_link=False),
              "cfsim-nominal": dict(randomize=False, extras="none", harness_link=True)}
DEFAULT_SIMS = "cfsim,cfsim-nominal,crazyflow,gpd-dyn,gpd-dmeas"
CRIT5_SIMS = ("crazyflow", "gpd-dyn")
CRIT5_MARGIN_PP = 10.0
FIRMWARE = "2026.08"
CFSIM_SEED = 777001        # fixed; this case list is not used for training


# ------------------------------------------------------------------------------------------------
# cfsim (in-process, main venv)
# ------------------------------------------------------------------------------------------------
def run_cfsim(case_set, policy_spec, out_path, randomize, extras, harness_link, delay=1, noise=0.0, seed=0,
              cfsim_seed=CFSIM_SEED):
    """Same cases in cfsim.CFEnv (air spawn). The spawn is then moved to exactly (0, 0, z0 + z_rest) with yaw 0 and
    the takeoff frame below it (rebuilding the rows with cfsim.core.init_state exactly as CFEnv._reset does for an
    air spawn), so start, targets and room geometry equal the reference runs."""
    from cfsim import state as st
    from cfsim.core import init_state
    from cfsim.env import CFEnv
    from cfsim.params import P_G, P_MASS, P_Z_REST

    cases = case_set["cases"]
    cmd_hz = int(case_set.get("cmd_hz", 100))
    targets, n_steps, seg = cl.case_schedule(case_set, cmd_hz)
    C, K = len(cases), int(n_steps.max())
    t0 = time.time()
    env = CFEnv(C, seed=cfsim_seed, extras=extras, randomize=randomize, spawn="air", spawn_yaw=0.0,
                auto_reset=False, max_time_s=K / cmd_hz + 1.0, drones_per_world=1, drones_on_dongle=2,
                firmware=FIRMWARE, cmd_hz=cmd_hz)
    env.reset()
    P = env.P
    z_rest = P[:, P_Z_REST]
    start = np.array([c["start"] for c in cases], float)
    pos = start + np.column_stack([np.zeros(C), np.zeros(C), z_rest])
    f_h = P[:, P_MASS] * P[:, P_G] / 4.0
    hov = np.floor(env.params.hover_thrust_u16(env.firmware))
    S = init_state(P, pos, rpy=np.zeros((C, 3)), motor_thrust=np.repeat(f_h[:, None], 4, axis=1),
                   landed=np.zeros(C, bool), unlocked=True, sp_thrust=hov,
                   p0=np.column_stack([np.zeros(C), np.zeros(C), z_rest]), flags=env.flags)
    env.S[:] = S
    env.obs = env.S[:, st.OBS:st.OBS + st.NOBS].copy()
    obs = env.obs.copy()

    policy, pol_meta = cl.load_policy(policy_spec, C, FIRMWARE)
    policy.reset()
    tel = cl.Telemetry(C, delay if harness_link else 0, noise if harness_link else 0.0, seed)
    buf = cl.TrajBuffer(C, K)
    alive = np.ones(C, bool)
    truth = env.truth()
    status = np.zeros(C, np.int64)
    hold = None
    for k in range(K + 1):
        tpos = truth["pos"] - np.column_stack([np.zeros(C), np.zeros(C), z_rest])   # takeoff frame
        tvel, trpy = truth["vel"], truth["rpy"]
        if k == 0:
            tel.reset(obs)
        seen = tel.push(obs)
        act_now = alive & (k <= n_steps)
        buf.pos[act_now, k], buf.vel[act_now, k], buf.rpy[act_now, k] = tpos[act_now], tvel[act_now], trpy[act_now]
        buf.log[act_now, k] = seen[act_now]
        code = cl.detect_crash(tpos, tvel, trpy, z_floor=0.0)
        code[(code == 0) & (status != 0)] = cl.CRASH_NAMES.index("sim_status")
        newc = act_now & (code > 0)
        buf.crash_step[newc], buf.crash_code[newc] = k, code[newc]
        alive &= ~newc
        if k == K or not (alive & (k < n_steps)).any():
            break
        tg = np.where(np.isfinite(targets[:, k]), targets[:, k], start)
        a = cl.policy_act(policy, seen, tg)
        if hold is None:
            hold = a.copy()
        live = alive & (k < n_steps)
        a = np.where(live[:, None], a, hold)
        buf.action[live, k] = a[live]
        obs, _, term, trunc, info = env.step(a)
        status = np.where(term, info["status"], status)
        truth = {"pos": info["truth"]["pos"], "vel": info["truth"]["vel"], "rpy": info["truth"]["rpy"]}
    meta = {"sim": "cfsim", "randomize": randomize, "extras": extras, "firmware": FIRMWARE, "cfsim_seed": cfsim_seed,
            "drones_on_dongle": 2, "harness_delay_steps": delay if harness_link else 0,
            "harness_noise": noise if harness_link else 0.0,
            "link": "harness delay/noise" if harness_link else "cfsim's own radio/estimator model (no harness delay)",
            "spawn": "air, moved to exactly (0, 0, z0 + z_rest), yaw 0, takeoff frame origin (0, 0, z_rest)",
            "mass_mean": float(P[:, P_MASS].mean()), "policy": pol_meta, "cmd_hz": cmd_hz, "n_cases": C,
            "status_names": list(st.STATUS_NAMES), "wall_s": time.time() - t0}
    buf.save(out_path, targets, n_steps, cmd_hz, meta)
    return out_path


# ------------------------------------------------------------------------------------------------
def run_ref(sim, case_path, policy_spec, out_path, mass, delay, noise, seed):
    sub, extra, env_extra = REF_SIMS[sim]
    py = REFS / sub / ".venv" / "bin" / "python"
    if not py.exists():
        raise FileNotFoundError(f"{py} missing (see refs/README.md)")
    argv = [str(py), str(REFS / sub / "closed_loop.py"), "--cases", str(case_path), "--policy", policy_spec,
            "--out", str(out_path), "--mass", mass, "--delay", str(delay), "--noise", str(noise), "--seed", str(seed),
            "--firmware", FIRMWARE, *extra]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **env_extra)
    r = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, env=env, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"{sim} closed_loop failed ({r.returncode}):\n{r.stderr[-3000:]}")
    return out_path


# ------------------------------------------------------------------------------------------------
def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Two-sided (1 - alpha) Clopper-Pearson interval for k successes of n (fractions)."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def metrics_from_file(path, seg=None):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    cmd_hz = int(meta.get("cmd_hz", 100))
    seg = seg or int(round(xsim_cases.SEG_S * cmd_hz))
    segs, per_case, est = [], [], []
    for i in range(len(d["n_steps"])):
        ms = cl.segment_metrics(d["pos"][i], d["target"][i], int(d["n_steps"][i]), int(d["crash_step"][i]), seg,
                                cmd_hz)
        segs += ms
        per_case.append([m["success"] for m in ms])
        est += cl.segment_metrics(d["log"][i, :, :3], d["target"][i], int(d["n_steps"][i]), int(d["crash_step"][i]),
                                  seg, cmd_hz)
    succ = np.array([m["success"] for m in segs])
    succ_any = np.array([m["success_any"] for m in segs])
    ci = clopper_pearson(int(succ.sum()), int(succ.size))
    ttt = np.array([m["time_to_target"] for m in segs])
    rms = np.array([m["hover_rms"] for m in segs])
    crashed = d["crash_step"] >= 0
    reasons = Counter(r for r, c in zip(d["crash_reason"].tolist(), crashed) if c)
    tilt = cl.tilt_deg(d["rpy"].reshape(-1, 3)).reshape(d["rpy"].shape[:2])
    thr = d["action"][..., 3]
    valid = np.isfinite(thr)
    return {
        "n_cases": int(len(d["n_steps"])), "n_segments": int(len(segs)),
        "success_pct": float(100 * succ.mean()),
        "success_k": int(succ.sum()),
        "success_lcb95_pct": float(100 * ci[0]), "success_ucb95_pct": float(100 * ci[1]),
        "success_any_pct": float(100 * succ_any.mean()),
        "est_success_any_pct": float(100 * np.mean([m["success_any"] for m in est])),
        # same metric on the position the policy SAW (estimate after delay/noise) - separates estimator drift
        "est_success_pct": float(100 * np.mean([m["success"] for m in est])),
        "crash_pct": float(100 * np.mean(crashed & ~np.isin(d["crash_reason"], ["landed"]))),
        "landed_pct": float(100 * np.mean(d["crash_reason"] == "landed")),
        "crash_reasons": dict(reasons),
        "median_time_to_target_s": float(np.nanmedian(ttt)) if np.isfinite(ttt).any() else float("nan"),
        "reached_pct": float(100 * np.isfinite(ttt).mean()),
        "hover_rms_m": float(np.nanmean(rms)) if np.isfinite(rms).any() else float("nan"),
        "max_tilt_deg_median": float(np.nanmedian(np.nanmax(tilt, axis=1))),
        "thrust_sat_pct": float(100 * np.mean(thr[valid] >= 59999)) if valid.any() else float("nan"),
        "failed_segments": [(i, j) for i, row in enumerate(per_case) for j, s in enumerate(row) if not s],
        "wall_s": meta.get("wall_s"), "meta": meta,
    }


def criterion5(results, student_tag):
    """results[(policy_tag, sim, mass)] -> metrics. Returns rows + overall verdict."""
    rows, ok_all, any_row = [], True, False
    masses = sorted({m for (_, _, m) in results})
    for sim in CRIT5_SIMS:
        for mass in masses:
            e, s = results.get(("expert", sim, mass)), results.get((student_tag, sim, mass))
            if e is None or s is None:
                continue
            any_row = True
            need = e["success_pct"] - CRIT5_MARGIN_PP
            ok = s["success_pct"] >= need
            ok_all &= ok
            rows.append({"sim": sim, "mass": mass, "expert_pct": e["success_pct"], "student_pct": s["success_pct"],
                         "threshold_pct": need, "pass": bool(ok)})
    return rows, (ok_all if any_row else None)


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def fmt(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def write_report(results, tags, sims, masses, crit_rows, verdict, path_md, case_set, args):
    L = [f"# Cross-sim closed-loop results ({date.today().isoformat()})", "",
         f"Cases: {len(case_set['cases'])} (`{_rel(Path(args.out) / 'cases.json')}`, seed {case_set['seed']}), "
         f"{sum(len(c['targets']) for c in case_set['cases'])} target segments of {case_set['seg_s']} s; air spawn "
         f"at {case_set['start']}; success = true distance <= 0.10 m on every sample of the LAST 1.0 s of the segment "
         f"(pre-registered rule; 'any 1-s run' rule in brackets), no "
         f"crash. Success 95 % CI: Clopper-Pearson over segments. Harness link for the references and cfsim-nominal: delay {args.delay} step(s) of 10 ms, noise "
         f"{args.noise}. Firmware {FIRMWARE}.", "",
         "| policy | sim | mass | success % (any-run rule) | 95 % CI | success on estimate % | crash % | median time-to-target s | hover RMS m | reached % | "
         "max tilt ° (median) | thrust cap % | wall s |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag in tags:
        for sim in sims:
            for mass in (masses if sim in REF_SIMS else ["—"]):
                r = results.get((tag, sim, mass if sim in REF_SIMS else "matched"))
                if r is None:
                    continue
                L.append(f"| {tag} | {sim} | {mass if sim in REF_SIMS else 'cfsim'} | {fmt(r['success_pct'])} "
                         f"({fmt(r['success_any_pct'])}) | {fmt(r['success_lcb95_pct'])}–{fmt(r['success_ucb95_pct'])} | "
                         f"{fmt(r['est_success_pct'])} | {fmt(r['crash_pct'])} | {fmt(r['median_time_to_target_s'], 2)} | "
                         f"{fmt(r['hover_rms_m'], 3)} | {fmt(r['reached_pct'])} | {fmt(r['max_tilt_deg_median'])} | "
                         f"{fmt(r['thrust_sat_pct'])} | {fmt(r['wall_s'])} |")
    L.append("")
    if crit_rows:
        L += ["## Criterion 5 (pre-registered): student success >= that sim's expert success - 10 pp", "",
              "| sim | mass | expert % | student % | threshold % | result |", "|---|---|---|---|---|---|"]
        for r in crit_rows:
            L.append(f"| {r['sim']} | {r['mass']} | {fmt(r['expert_pct'])} | {fmt(r['student_pct'])} | "
                     f"{fmt(r['threshold_pct'])} | **{'PASS' if r['pass'] else 'FAIL'}** |")
        L += ["", f"Overall criterion 5 (all rows must pass): **{'PASS' if verdict else 'FAIL'}**", ""]
    else:
        L += ["Criterion 5: not evaluated (no student policy in this run).", ""]
    path_md.write_text("\n".join(L))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="expert", help="expert | <path>.npz (student; the expert is run as well) "
                                                       "| standin")
    ap.add_argument("--sims", default=DEFAULT_SIMS, help=f"comma list from {list(CFSIM_SIMS) + list(REF_SIMS)}")
    ap.add_argument("--mass", default="matched,native", help="matched | native | matched,native")
    ap.add_argument("--n-cases", type=int, default=64)
    ap.add_argument("--case-seed", type=int, default=xsim_cases.SEED, help="case-list seed (default 20261204)")
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-expert", action="store_true", help="with a student: do not (re)run the expert")
    ap.add_argument("--reuse", action="store_true", help="reuse existing trajectory files")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    case_path = xsim_cases.write_cases(out / "cases.json", args.n_cases, args.case_seed)
    case_set = json.loads(case_path.read_text())
    sims = [s.strip() for s in args.sims.split(",") if s.strip()]
    bad = [s for s in sims if s not in CFSIM_SIMS and s not in REF_SIMS]
    if bad:
        raise SystemExit(f"unknown sims {bad}")
    masses = [m.strip() for m in args.mass.split(",")]
    pols = []                     # (tag, spec)
    if args.policy in ("expert", "standin"):
        pols.append((args.policy, args.policy))
    else:
        spec = str(Path(args.policy).resolve())
        if not args.no_expert:
            pols.append(("expert", "expert"))
        pols.append(("student", spec))

    jobs = []
    for tag, spec in pols:
        for sim in sims:
            for mass in (masses if sim in REF_SIMS else ["matched"]):
                jobs.append((tag, spec, sim, mass, out / f"traj_{tag}_{sim}_{mass}.npz"))

    def run(job):
        tag, spec, sim, mass, path = job
        if args.reuse and path.exists():
            return job, None
        t = time.time()
        try:
            if sim in CFSIM_SIMS:
                c = CFSIM_SIMS[sim]
                run_cfsim(case_set, spec, path, c["randomize"], c["extras"], c["harness_link"], args.delay,
                          args.noise, args.seed)
            else:
                run_ref(sim, case_path, spec, path, mass, args.delay, args.noise, args.seed)
        except Exception as e:  # noqa: BLE001
            return job, f"{type(e).__name__}: {e}"
        print(f"  {tag:8s} {sim:14s} {mass:8s} done in {time.time() - t:5.1f} s", flush=True)
        return job, None

    # cfsim jobs in this process (numba, sequential); reference jobs as parallel subprocesses
    ref_jobs = [j for j in jobs if j[2] in REF_SIMS]
    cf_jobs = [j for j in jobs if j[2] in CFSIM_SIMS]
    errors = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run, j) for j in ref_jobs]
        for j in cf_jobs:
            _, err = run(j)
            if err:
                errors[j[:4]] = err
        for f in futs:
            j, err = f.result()
            if err:
                errors[j[:4]] = err
    for k, e in errors.items():
        print(f"  ! {k}: {e[:2000]}", file=sys.stderr)

    results = {}
    for tag, spec, sim, mass, path in jobs:
        if path.exists() and (tag, spec, sim, mass) not in errors:
            results[(tag, sim, mass)] = metrics_from_file(path)
    tags = [t for t, _ in pols]
    crit_rows, verdict = criterion5(results, "student") if "student" in tags else ([], None)
    js = {"date": date.today().isoformat(), "cases": str(case_path), "policy": args.policy, "sims": sims,
          "masses": masses, "delay": args.delay, "noise": args.noise, "firmware": FIRMWARE,
          "results": [{"policy": t, "sim": s, "mass": m, **{k: v for k, v in r.items() if k != "meta"},
                       "meta": r["meta"]} for (t, s, m), r in results.items()],
          "criterion5": {"rows": crit_rows, "pass": verdict, "sims": list(CRIT5_SIMS),
                         "margin_pp": CRIT5_MARGIN_PP},
          "errors": {"|".join(k[:1] + k[2:]): v for k, v in errors.items()}}
    stem = "results" if "student" in tags else f"results_{tags[0]}"
    (out / f"{stem}.json").write_text(json.dumps(js, indent=1, default=cl._jd))
    md = write_report(results, tags, sims, masses, crit_rows, verdict, out / f"{stem}.md", case_set, args)
    print(md)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
