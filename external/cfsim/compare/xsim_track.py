"""Cross-sim check for MLP #2 "track" (plan-track.md criterion T5): moving-marker cases in Crazyflow and
gym-pybullet-drones (and cfsim-nominal for reference), through the closed-loop harness of compare/xsim.py.

    .venv/bin/python -m compare.xsim_track --policies models/track/student.npz models/track/student_scratch.npz \
        models/fly/student.npz        # the teacher (tracking_expert) always runs too

Cases (pre-registered): 64 = 16 per moving path type (1 line, 2 circle/figure-8, 3 wander, 4 MLP #1 replay from the
TEST bank), generated with cfsim.track_task.PathGen (seed 20261205) for a drone hovering at rest at (0, 0, 1.0) m,
yaw 0, in the harness room (6 x 6 x 3 m, start at the centre): allowed volume x, y in [-2.2, 2.2], z in [0.3, 2.0],
speed U(0.1, 0.5) m/s, 12 s. The marker (N, 6) [x, y, z, vx, vy, vz] goes to every policy (MLP #1 / PositionExpert
use the position only). Harness link: telemetry delay 1 step (10 ms), noise 0.
T5 metric per (sim, mass) row: mean over non-crashed cases of the TRUE 3-D tracking error over t in [2, 12] s (the
reference sims have no estimator model; the policy sees the truth one step late). PASS iff in every row MLP #2 <=
1.5 x the teacher's AND MLP #2 crashes in at most 1 more case than the teacher.
Outputs compare/out/xsim_track/: cases.json + markers.npz, traj_<tag>_<sim>_<mass>.npz (bulky, untracked),
results.json, results.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

from . import xsim
from .xsim import REF_SIMS, cl, run_ref

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "compare" / "out" / "xsim_track"
SEED = 20261205
N_PER_TYPE = 16
START = (0.0, 0.0, 1.0)
EPISODE_S = 12.0
CATCHUP_S = 2.0
T5_SIMS = ("crazyflow", "gpd-dyn")
T5_RATIO = 1.5
T5_EXTRA_CRASHES = 1
TYPE_NAMES = {1: "line", 2: "circle8", 3: "wander", 4: "replay"}


def default_tag(path) -> str:
    p = Path(path).resolve()
    known = {ROOT / "models/track/student.npz": "mlp2", ROOT / "models/track/student_scratch.npz": "mlp2_scratch",
             ROOT / "models/fly/student.npz": "mlp1"}
    return known.get(p, p.stem)


def make_cases(out_dir: Path, seed: int = SEED, n_per_type: int = N_PER_TYPE, bank_split: str = "test") -> Path:
    from cfsim.track_task import PathGen, clip_volume
    from train import track_bank
    rng = np.random.default_rng(seed)
    room = np.array([-cl.ROOM["size_x"] / 2, cl.ROOM["size_x"] / 2, -cl.ROOM["size_y"] / 2, cl.ROOM["size_y"] / 2])
    lo, hi = clip_volume(room)
    gen = PathGen(rng, lo, hi, horizon_s=EPISODE_S, hz=100)
    bank = track_bank.load(bank_split)
    p0 = np.array(START)
    cases, mk = [], []
    for ty in (1, 2, 3, 4):
        for _ in range(n_per_type):
            hold0 = rng.uniform(0.5, 1.5)
            if ty == 1:
                tl, V, f = gen.line(p0, hold0)
            elif ty == 2:
                tl, V, f = gen.circle8(p0, hold0)
            elif ty == 3:
                tl, V, f = gen.wander(p0, hold0)
            else:
                r = int(rng.integers(bank["pos"].shape[0]))
                tl, V, f = gen.replay(p0, hold0, bank["pos"][r].astype(float), bank["vel"][r].astype(float))
            m = tl.sample(gen.times)
            assert np.all(m[:, :3] >= lo - 1e-6) and np.all(m[:, :3] <= hi + 1e-6)
            cases.append({"id": len(cases), "start": list(START), "start_yaw": 0.0, "path_type": ty,
                          "path_name": TYPE_NAMES[ty], "speed": round(V, 4), "slow": round(f, 3)})
            mk.append(m)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "markers.npz", markers=np.array(mk))
    cs = {"version": 1, "kind": "track", "seed": seed, "cmd_hz": 100, "seg_s": EPISODE_S, "start": list(START),
          "episode_s": EPISODE_S, "marker_file": "markers.npz", "replay_bank": bank["path"],
          "volume": {"lo": lo.tolist(), "hi": hi.tolist()}, "room": dict(cl.ROOM),
          "note": "markers (C, 1201, 6) [x, y, z, vx, vy, vz] takeoff frame at 100 Hz", "cases": cases}
    p = out_dir / "cases.json"
    p.write_text(json.dumps(cs, indent=1))
    return p


def run_cfsim_track(case_set, policy_spec, out_path, delay=1, noise=0.0, seed=0):
    """cfsim-nominal (randomize False, extras none, harness delay/noise) on the moving-marker cases."""
    from cfsim import state as st
    from cfsim.core import init_state
    from cfsim.env import CFEnv
    from cfsim.params import P_G, P_MASS, P_Z_REST
    cases = case_set["cases"]
    targets, n_steps, _ = cl.case_schedule(case_set, 100)
    C, K = len(cases), int(n_steps.max())
    t0 = time.time()
    env = CFEnv(C, seed=xsim.CFSIM_SEED, extras="none", randomize=False, spawn="air", spawn_yaw=0.0,
                auto_reset=False, max_time_s=K / 100 + 1.0, drones_per_world=1, drones_on_dongle=2,
                firmware=xsim.FIRMWARE, cmd_hz=100)
    env.reset()
    P = env.P
    z_rest = P[:, P_Z_REST]
    start = np.array([c["start"] for c in cases], float)
    pos = start + np.column_stack([np.zeros(C), np.zeros(C), z_rest])
    f_h = P[:, P_MASS] * P[:, P_G] / 4.0
    hov = np.floor(env.params.hover_thrust_u16(env.firmware))
    env.S[:] = init_state(P, pos, rpy=np.zeros((C, 3)), motor_thrust=np.repeat(f_h[:, None], 4, axis=1),
                          landed=np.zeros(C, bool), unlocked=True, sp_thrust=hov,
                          p0=np.column_stack([np.zeros(C), np.zeros(C), z_rest]), flags=env.flags)
    obs = env.S[:, st.OBS:st.OBS + st.NOBS].copy()
    policy, pol_meta = cl.load_policy(policy_spec, C, xsim.FIRMWARE)
    policy.reset()
    tel = cl.Telemetry(C, delay, noise, seed)
    buf = cl.TrajBuffer(C, K)
    alive = np.ones(C, bool)
    truth = env.truth()
    status = np.zeros(C, np.int64)
    for k in range(K + 1):
        tpos = truth["pos"] - np.column_stack([np.zeros(C), np.zeros(C), z_rest])
        if k == 0:
            tel.reset(obs)
        seen = tel.push(obs)
        buf.pos[alive, k], buf.vel[alive, k], buf.rpy[alive, k] = tpos[alive], truth["vel"][alive], truth["rpy"][alive]
        buf.log[alive, k] = seen[alive]
        code = cl.detect_crash(tpos, truth["vel"], truth["rpy"], z_floor=0.0)
        code[(code == 0) & (status != 0)] = cl.CRASH_NAMES.index("sim_status")
        newc = alive & (code > 0)
        buf.crash_step[newc], buf.crash_code[newc] = k, code[newc]
        alive &= ~newc
        if k == K or not alive.any():
            break
        a = cl.policy_act(policy, seen, cl.target_at(targets, k, start))
        buf.action[alive, k] = a[alive]
        obs, _, term, _, info = env.step(a)
        status = np.where(term, info["status"], status)
        truth = {"pos": info["truth"]["pos"], "vel": info["truth"]["vel"], "rpy": info["truth"]["rpy"]}
    meta = {"sim": "cfsim-nominal", "randomize": False, "extras": "none", "harness_delay_steps": delay,
            "harness_noise": noise, "policy": pol_meta, "cmd_hz": 100, "n_cases": C, "wall_s": time.time() - t0}
    buf.save(out_path, targets, n_steps, 100, meta)
    return out_path


def track_metrics(path, cases) -> dict:
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    tg = d["target"][..., :3]
    a = int(round(CATCHUP_S * 100))
    rows = []
    for i in range(len(d["n_steps"])):
        ns = int(d["n_steps"][i])
        cs = int(d["crash_step"][i])
        crashed = cs >= 0 and d["crash_reason"][i] != "landed"
        b = ns + 1 if cs < 0 else cs
        et = np.linalg.norm(d["pos"][i, a:b] - tg[i, a:b], axis=1)
        ee = np.linalg.norm(d["log"][i, a:b, :3] - tg[i, a:b], axis=1)
        rows.append({"crash": bool(cs >= 0), "crash_reason": str(d["crash_reason"][i]) if cs >= 0 else "",
                     "err_true": float(np.nanmean(et)) if et.size else float("nan"),
                     "err_seen": float(np.nanmean(ee)) if ee.size else float("nan"),
                     "max_true": float(np.nanmax(et)) if et.size else float("nan"), "type": cases[i]["path_type"],
                     "hard_crash": bool(crashed)})
    ok = [r for r in rows if not r["crash"]]

    def mean(key, rr):
        v = [r[key] for r in rr if np.isfinite(r[key])]
        return float(np.mean(v)) if v else float("nan")
    out = {"n_cases": len(rows), "n_crash": int(sum(r["crash"] for r in rows)),
           "crash_reasons": sorted({r["crash_reason"] for r in rows if r["crash"]}),
           "err_true_mean_m": mean("err_true", ok), "err_seen_mean_m": mean("err_seen", ok),
           "max_true_p95_m": float(np.percentile([r["max_true"] for r in ok], 95)) if ok else float("nan"),
           "per_type_err_true_m": {TYPE_NAMES[t]: mean("err_true", [r for r in ok if r["type"] == t]) for t in TYPE_NAMES},
           "wall_s": meta.get("wall_s"), "meta": meta}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="*", default=["models/track/student.npz"],
                    help="npz files; the first one is MLP #2 for T5; the teacher (tracking_expert) always runs")
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--sims", default="crazyflow,gpd-dyn,cfsim-nominal")
    ap.add_argument("--mass", default="matched,native")
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--case-seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    case_path = make_cases(out, args.case_seed)
    case_set = cl.load_cases(case_path)
    sims = [s.strip() for s in args.sims.split(",") if s.strip()]
    masses = [m.strip() for m in args.mass.split(",")]
    tags = args.tags or [default_tag(p) for p in args.policies]
    pols = [("teacher", "tracking_expert")] + [(t, str(Path(p).resolve())) for t, p in zip(tags, args.policies)]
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
            if sim == "cfsim-nominal":
                run_cfsim_track(case_set, spec, path, args.delay, args.noise, args.seed)
            else:
                run_ref(sim, case_path, spec, path, mass, args.delay, args.noise, args.seed)
        except Exception as e:  # noqa: BLE001
            return job, f"{type(e).__name__}: {e}"
        print(f"  {tag:14s} {sim:14s} {mass:8s} done in {time.time() - t:5.1f} s", flush=True)
        return job, None

    errors = {}
    ref_jobs = [j for j in jobs if j[2] in REF_SIMS]
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run, j) for j in ref_jobs]
        for j in [j for j in jobs if j[2] not in REF_SIMS]:
            _, err = run(j)
            if err:
                errors[j[:4]] = err
        for f in futs:
            j, err = f.result()
            if err:
                errors[j[:4]] = err
    for k, e in errors.items():
        print(f"  ! {k}: {e[:2000]}", file=sys.stderr)
    res = {}
    for tag, spec, sim, mass, path in jobs:
        if path.exists() and (tag, spec, sim, mass) not in errors:
            res[(tag, sim, mass)] = track_metrics(path, case_set["cases"])
    mlp2 = tags[0] if tags else None
    rows, ok_all = [], True
    for sim in T5_SIMS:
        for mass in masses:
            e, s = res.get(("teacher", sim, mass)), res.get((mlp2, sim, mass))
            if e is None or s is None:
                ok_all = False
                continue
            thr = T5_RATIO * e["err_true_mean_m"]
            ok = bool(s["err_true_mean_m"] <= thr and s["n_crash"] <= e["n_crash"] + T5_EXTRA_CRASHES)
            ok_all &= ok
            rows.append({"sim": sim, "mass": mass, "teacher_err_m": e["err_true_mean_m"],
                         "mlp2_err_m": s["err_true_mean_m"], "threshold_m": thr, "ratio": s["err_true_mean_m"] /
                         e["err_true_mean_m"], "teacher_crashes": e["n_crash"], "mlp2_crashes": s["n_crash"],
                         "pass": ok})
    js = {"date": date.today().isoformat(), "cases": str(case_path), "n_cases": len(case_set["cases"]),
          "case_seed": args.case_seed, "policies": dict(pols), "sims": sims, "masses": masses, "delay": args.delay,
          "noise": args.noise, "catchup_s": CATCHUP_S,
          "results": [{"policy": t, "sim": s, "mass": m, **{k: v for k, v in r.items()}}
                      for (t, s, m), r in res.items()],
          "T5": {"rows": rows, "pass": ok_all if rows else None, "mlp2_tag": mlp2, "ratio": T5_RATIO,
                 "extra_crashes": T5_EXTRA_CRASHES},
          "errors": {"|".join(k[:1] + k[2:]): v for k, v in errors.items()}}
    (out / "results.json").write_text(json.dumps(js, indent=1, default=cl._jd))
    L = [f"# Cross-sim moving-marker results (T5, {date.today().isoformat()})", "",
         f"{len(case_set['cases'])} cases (16 per moving type, seed {args.case_seed}), 12 s, air spawn at {list(START)}, "
         f"harness delay {args.delay} step(s), noise {args.noise}. Error = mean TRUE 3-D distance to the marker over "
         f"[2, 12] s, non-crashed cases.", "",
         "| policy | sim | mass | mean err m | line | circle8 | wander | replay | crashes | wall s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (t, s, m), r in res.items():
        pt = r["per_type_err_true_m"]
        L.append(f"| {t} | {s} | {m} | {r['err_true_mean_m']:.4f} | {pt['line']:.4f} | {pt['circle8']:.4f} | "
                 f"{pt['wander']:.4f} | {pt['replay']:.4f} | {r['n_crash']} | {xsim.fmt(r['wall_s'])} |")
    L += ["", f"## T5: {mlp2} error <= {T5_RATIO} x teacher and crashes <= teacher + {T5_EXTRA_CRASHES}", "",
          "| sim | mass | teacher m | MLP #2 m | ratio | threshold m | crashes T/M | result |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['sim']} | {r['mass']} | {r['teacher_err_m']:.4f} | {r['mlp2_err_m']:.4f} | {r['ratio']:.2f} | "
                 f"{r['threshold_m']:.4f} | {r['teacher_crashes']}/{r['mlp2_crashes']} | **{'PASS' if r['pass'] else 'FAIL'}** |")
    L += ["", f"Overall T5: **{'PASS' if (rows and ok_all) else 'FAIL'}**", ""]
    (out / "results.md").write_text("\n".join(L))
    print("\n".join(L))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
