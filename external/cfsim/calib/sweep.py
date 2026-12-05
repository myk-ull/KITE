"""Multi-seed synthetic recovery sweeps for the calibration fits (audit-ml M2, M3). Reports the PASS RATE against the
pre-registered tolerances of plan-deploy.md acceptance #4 (motor tau +-15 %, hover thrust +-2 %, drift sigma
+-30 %), never a single seed.

    .venv/bin/python -m calib.sweep tau   [--seeds 20] [--noise 0.02 0.05 0.10] [--design default|v2] [--kind white]
    .venv/bin/python -m calib.sweep drift [--seeds 20] [--design v2|v1]

``tau``: C4 flown by 2 perturbed drones per seed (tau x1.4 / x0.75, mass +6 / -5 %, ...; the PERTURB of
tests/test_calib_recovery.py) at each accelerometer noise level; reports per parameter the pass rate, sd, max error,
the 95 % CI coverage and how often the fit flags "not identified at this noise".
``drift``: C1 sets with and without a slow Flow-deck bias (cfsim est_vel_bias_*), fit of sigma and sigma_b.
Seeds start at 31000 (tau) and 32000 (drift): disjoint from the unit tests and from audit/ml_calib_*.py.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

NOMINAL_TAU = dict(tau_up=0.07, tau_down=0.09)
PERTURB = [dict(tau_up=0.098, tau_down=0.126, mass=0.0306 * 1.06, Ixx=1.45e-5 * 1.6, Iyy=1.45e-5 * 1.6,
                bat_r_int=0.30, soc0=1.0),
           dict(tau_up=0.0525, tau_down=0.0675, mass=0.0306 * 0.95, Ixx=1.45e-5 * 0.7, Iyy=1.45e-5 * 0.7,
                bat_r_int=0.15, soc0=1.0)]


def perturb():
    from .fit import NOM
    return [dict(p, bat_kp=NOM["bat_kp"]) for p in PERTURB]


def c4_design(name: str):
    """(FlightSpec, number of C4 flights per drone). default: the original single flight of 12 pairs of +-3000 u16
    x 0.3 s. v2: the day-1 design after audit-ml M2 (calib.flights.C4_V2). custom:amp,dur,pairs,spacing[,flights]."""
    from .flights import C4_OLD, C4_V2, c4_thrust_steps
    if name == "default":
        kw = dict(C4_OLD)
        return c4_thrust_steps(**{k: v for k, v in kw.items() if k != "flights"}), 1
    if name == "v2":
        kw = dict(C4_V2)
        nf = kw.pop("flights")
        return c4_thrust_steps(**kw), nf
    if name.startswith("custom:"):
        v = [float(x) for x in name.split(":")[1].split(",")]
        nf = int(v[4]) if len(v) > 4 else 1
        return c4_thrust_steps(amp=v[0], dur=v[1], pairs=int(v[2]), spacing=v[3]), nf
    raise ValueError(name)


def true_hover_u16(tp, tm=0.12):
    return tp["mass"] * tp["g"] * 65535.0 / (tm * tp["thrust_scale"] * sum(tp[f"mscale{i}"] for i in range(1, 5)))


def fly_c4_set(seed, design="v2", noise=0.02, kind="white"):
    """Per drone (2 perturbed drones), the list of its C4 flights of ``design`` (later flights: the SAME drone, all
    parameters copied, on a fresh pack, new noise)."""
    from .synth import fly_synthetic
    spec, nf = c4_design(design)
    logs = fly_synthetic(spec, n=2, seed=seed, overrides=perturb(), acc_noise_g=noise, acc_noise_kind=kind)
    per = [[lg] for lg in logs]
    for f in range(1, nf):
        more = fly_synthetic(spec, n=2, seed=seed + 100000 * f, overrides=[lg.meta["true_params"] for lg in logs],
                             nuisance_scale=0.0, acc_noise_g=noise, acc_noise_kind=kind)
        for i in range(2):
            per[i].append(more[i])
    return spec, per


def _tau_one(args):
    seed, noise, design, kind, n_boot = args
    from . import fit
    spec, per = fly_c4_set(seed, design, noise, kind)
    out = []
    for lgs in per:
        lg = lgs[0]
        tp = lg.meta["true_params"]
        m = fit.fit_motor_tau(lgs, n_boot=n_boot, seed=seed)
        h = fit.fit_hover_thrust(lgs)
        row = {"seed": seed, "drone": lg.meta["drone"], "noise_meas": m["acc_noise"]["sd_g"] if m["acc_noise"]
               and m["acc_noise"].get("ok") else float("nan"),
               "hover": h["u_hover"] / true_hover_u16(tp) - 1 if h["ok"] else float("nan"),
               "identifiable": m["identifiable"],
               "skipped": sum(e["status"] != "done" for g in lgs for e in g.events),
               "z_dev": max(float(np.abs(g.truth["pos_takeoff"][g.phase == 2, 2] - spec.height).max()) for g in lgs),
               "vbat_end": float(np.mean([g.obs[g.phase == 2, 12][-50:].mean() for g in lgs])),
               "policy_s": float((lg.phase == 2).sum() * lg.dt), "n_flights": len(lgs)}
        for k in ("tau_up", "tau_down"):
            row[k] = m[k] / tp[k] - 1
            row[k + "_in_ci"] = m["ci95"][k][0] <= tp[k] <= m["ci95"][k][1]
            row[k + "_hw"] = m["ci95_rel_halfwidth"][k]
            row[k + "_in_ci_noise"] = m["ci95_noise"][k][0] <= tp[k] <= m["ci95_noise"][k][1]
            if m["ci95_boot"]:
                row[k + "_in_ci_boot"] = m["ci95_boot"][k][0] <= tp[k] <= m["ci95_boot"][k][1]
        out.append(row)
    return out


def _summ(rows, key, tol):
    e = np.array([r[key] for r in rows], float)
    return (f"{key:9s} pass(+-{100 * tol:.0f} %) {np.mean(np.abs(e) <= tol):5.0%}  mean {100 * np.nanmean(e):+5.1f} %"
            f"  sd {100 * np.nanstd(e):4.1f} %  max|err| {100 * np.nanmax(np.abs(e)):5.1f} %")


def run_tau(seeds, noises, design="default", kind="white", n_boot=40, workers=None, print_fn=print):
    res = {}
    jobs = [(s, nz, design, kind, n_boot) for nz in noises for s in seeds]
    with ProcessPoolExecutor(workers or min(12, os.cpu_count() or 2)) as ex:
        rows = [r for rr in ex.map(_tau_one, jobs) for r in rr]
    for nz in noises:
        rs = [r for r, j in zip(rows, [j for j in jobs for _ in (0, 1)]) if j[1] == nz]
        res[nz] = rs
        print_fn(f"--- C4 design {design}, acc.z noise {nz:.2f} g ({kind}), {len(rs)} drone-flights; measured noise "
                 f"{np.nanmean([r['noise_meas'] for r in rs]):.3f} g")
        print_fn("  " + _summ(rs, "hover", 0.02))
        for k in ("tau_up", "tau_down"):
            idf = np.array([r["identifiable"] for r in rs])
            ok = np.abs([r[k] for r in rs]) <= 0.15
            print_fn("  " + _summ(rs, k, 0.15) + f"  CI95 coverage {np.mean([r[k + '_in_ci'] for r in rs]):4.0%}"
                     f" (noise-CI {np.mean([r[k + '_in_ci_noise'] for r in rs]):4.0%}"
                     + (f", boot {np.mean([r.get(k + '_in_ci_boot', np.nan) for r in rs]):4.0%})" if n_boot else ")")
                     + f"  median CI half-width {100 * np.median([r[k + '_hw'] for r in rs]):.0f} %")
            print_fn(f"            flagged not-identified {np.mean(~idf):4.0%}; pass among identified "
                     f"{ok[idf].mean() if idf.any() else float('nan'):4.0%}")
        for d in (0, 1):
            print_fn(f"  drone {d}: tau_up mean {100 * np.mean([r['tau_up'] for r in rs if r['drone'] == d]):+.1f} %, "
                     f"tau_down mean {100 * np.mean([r['tau_down'] for r in rs if r['drone'] == d]):+.1f} %")
        zd = np.array([r["z_dev"] for r in rs])
        print_fn(f"  identified (both tau) {np.mean([r['identifiable'] for r in rs]):4.0%}; skipped/aborted steps "
                 f"{sum(r['skipped'] for r in rs)}; true |z - h| max: median {np.median(zd):.2f} m, worst "
                 f"{zd.max():.2f} m; {rs[0]['n_flights']} flight(s) of {rs[0]['policy_s']:.0f} s policy time; vbat "
                 f"at end {np.mean([r['vbat_end'] for r in rs]):.2f} V")
    return res


# ------------------------------------------------------------------------------------------------ drift
DRIFT_TRUTHS = {
    # name: overrides of the synthetic drones (cfsim est_vel_* after fix-sim-ml's M4 bias term)
    "no_bias": {"est_vel_sigma": 0.03, "est_vel_bias_sigma": 0.0},
    "nominal": {"est_vel_sigma": 0.0193, "est_vel_bias_sigma": 0.0035, "est_vel_bias_tau": 15.0},
    "bias": {"est_vel_sigma": 0.0193, "est_vel_bias_sigma": 0.006, "est_vel_bias_tau": 15.0},
    "bias_only": {"est_vel_sigma": 0.005, "est_vel_bias_sigma": 0.008, "est_vel_bias_tau": 15.0},
}


# append "-last" to a design name to use only the last MARK of each flight (one reading per flight)
C1_DESIGNS = {"v1": [(30.0, 8)],                     # the old post-hoc 24-flight design
              "v2": [(10.0, 4), (30.0, 4)],          # day-1 design after audit-ml M3 (24 flights)
              "v2x2": [(10.0, 8), (30.0, 8)],        # 48 flights
              "short": [(2.0, 4), (30.0, 4)],        # 2 s hold + 2 s MARK vs 30 s (24 flights)
              "short48": [(2.0, 8), (30.0, 8)]}


def drift_set(seed, truth, design="v2", **fly_kw):
    """Synthetic C1 set (per height 0.5 / 1.0 / 2.0 m, see C1_DESIGNS)."""
    from .flights import c1_hover
    from .synth import fly_synthetic
    ov = DRIFT_TRUTHS[truth] if isinstance(truth, str) else truth
    logs = []
    plan = C1_DESIGNS[design]
    for j, h in enumerate((0.5, 1.0, 2.0)):
        for q, (T, n) in enumerate(plan):
            logs += fly_synthetic(c1_hover(h, hold_s=T), n=n, seed=seed * 100 + 10 * j + q, overrides=ov, **fly_kw)
    return logs


def _drift_one(args):
    seed, truth, design = args
    from . import fit
    ov = DRIFT_TRUTHS[truth]
    last = design.endswith("-last")
    logs = drift_set(seed, truth, design.replace("-last", ""))
    r = fit.fit_drift(logs, tau_b=ov.get("est_vel_bias_tau", 15.0), last_mark_only=last)
    return {"seed": seed, "truth": truth, "sigma": r["est_vel_sigma"], "sigma_b": r["est_vel_bias_sigma"],
            "ci": r["ci95"], "ci_b": r["ci95_bias"], "pred4": r["pred_rms_4s"], "true4": _true_rms(ov, 4.0),
            "pred30": r["pred_rms_30s"], "true30": _true_rms(ov, 30.0), "lr": r["bias_test"]["p_value"],
            "pred12": r["pred_rms_h1"]["12s"], "true12": _true_rms(ov, 12.0),
            "ci4": r["pred_rms_h1_ci95"]["4s"], "ou4": r["ou_only"]["pred_rms_h1_4s"]}


def _true_rms(ov, T, h=1.0):
    from .fit import NOM, ou_var_const
    s = ov.get("est_vel_sigma", NOM["est_vel_sigma"])
    sb = ov.get("est_vel_bias_sigma", NOM.get("est_vel_bias_sigma", 0.0))
    tb = ov.get("est_vel_bias_tau", NOM.get("est_vel_bias_tau", 15.0))
    m = max(1.0, h / 0.5)
    return math.sqrt(m * m * (ou_var_const(s, NOM["est_vel_tau"], T) + ou_var_const(sb, tb, T)))


def run_drift(seeds, truths=("no_bias", "bias"), design="v2", workers=None, print_fn=print):
    jobs = [(s, t, design) for t in truths for s in seeds]
    with ProcessPoolExecutor(workers or min(12, os.cpu_count() or 2)) as ex:
        rows = list(ex.map(_drift_one, jobs))
    out = {}
    for t in truths:
        rs = [r for r in rows if r["truth"] == t]
        out[t] = rs
        ov = DRIFT_TRUTHS[t]
        s_true, b_true = ov["est_vel_sigma"], ov["est_vel_bias_sigma"]
        es = np.array([r["sigma"] / s_true - 1 for r in rs])
        cov = np.mean([r["ci"][0] <= s_true <= r["ci"][1] for r in rs])
        covb = np.mean([r["ci_b"][0] <= b_true <= r["ci_b"][1] for r in rs])
        e4 = np.array([r["pred4"] / r["true4"] - 1 for r in rs])
        e30 = np.array([r["pred30"] / r["true30"] - 1 for r in rs])
        e12 = np.array([r["pred12"] / r["true12"] - 1 for r in rs])
        eou = np.array([r["ou4"] / r["true4"] - 1 for r in rs])
        c4 = np.mean([r["ci4"][0] <= r["true4"] <= r["ci4"][1] for r in rs])
        print_fn(f"--- C1 design {design}, truth {t} {ov}, {len(rs)} seeds")
        print_fn(f"  sigma     pass(+-30 %) {np.mean(np.abs(es) <= 0.30):4.0%}  mean {100 * es.mean():+5.1f} %  sd "
                 f"{100 * es.std():4.1f} %  max {100 * np.abs(es).max():5.1f} %  CI95 coverage {cov:4.0%}")
        sb = np.array([r["sigma_b"] for r in rs])
        print_fn(f"  sigma_b   truth {b_true:.4f}: mean {sb.mean():.4f} sd {sb.std():.4f}  CI95 coverage {covb:4.0%}"
                 f"  bias detected (LR p<0.05) {np.mean([r['lr'] < 0.05 for r in rs]):4.0%}")
        print_fn(f"  predicted per-axis drift RMS at h=1 m: 4 s pass(+-30 %) {np.mean(np.abs(e4) <= 0.30):4.0%} "
                 f"(mean {100 * e4.mean():+.0f} %, max {100 * np.abs(e4).max():.0f} %); 30 s pass "
                 f"{np.mean(np.abs(e30) <= 0.30):4.0%} (mean {100 * e30.mean():+.0f} %, max "
                 f"{100 * np.abs(e30).max():.0f} %); 12 s pass {np.mean(np.abs(e12) <= 0.30):4.0%}; 4 s CI95 "
                 f"coverage {c4:4.0%}")
        print_fn(f"  old OU-only fit, predicted 4 s RMS: pass(+-30 %) {np.mean(np.abs(eou) <= 0.30):4.0%} (mean "
                 f"{100 * eou.mean():+.0f} %)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["tau", "drift"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    ap.add_argument("--design", default=None)
    ap.add_argument("--kind", default="white", choices=["white", "lpf"])
    ap.add_argument("--boot", type=int, default=40)
    ap.add_argument("--truths", nargs="+", default=["no_bias", "bias"])
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.what == "tau":
        s0 = 31000 if a.seed0 is None else a.seed0
        run_tau(range(s0, s0 + a.seeds), a.noise, a.design or "default", a.kind, a.boot, a.workers)
    else:
        s0 = 32000 if a.seed0 is None else a.seed0
        run_drift(range(s0, s0 + a.seeds), a.truths, a.design or "v2", a.workers)
    print(f"[{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
