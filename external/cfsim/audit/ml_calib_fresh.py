"""audit-ml: re-run the pre-registered calibration recoveries (plan-deploy.md acceptance #4) on FRESH seeds, plus
two structure-mismatch probes for the drift fit.

    .venv/bin/python audit/ml_calib_fresh.py [--seeds 10]

Pre-registered tolerances: motor tau +-15 %, roll rise +-15 %, hover thrust +-2 %, drift sigma +-30 %.
Seeds used here (7001.., 8001.., 9001..) are disjoint from the test file's (21, 100-102).
Probes (not acceptance): (a) drift generated with a different OU tau (1.0 s) at equal sigma*sqrt(tau):
the fit (tau fixed 0.2 s) reports sigma for tau 0.2; we compare sigma_fit*sqrt(0.2) with the truth's
sigma*sqrt(tau). (b) drift with the h/0.5 multiplier absent in the truth cannot be generated without editing cfsim;
skipped. Short-horizon consequence is computed analytically in the report.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from calib import fit  # noqa: E402
from calib.flights import c1_hover, c3_attitude_steps, c4_thrust_steps  # noqa: E402
from calib.replay import attitude_steps, summarize_steps  # noqa: E402
from calib.synth import fly_synthetic  # noqa: E402

NOM = fit.NOM
PERTURB = [dict(tau_up=0.098, tau_down=0.126, mass=0.0306 * 1.06, Ixx=1.45e-5 * 1.6, Iyy=1.45e-5 * 1.6,
                bat_r_int=0.30, bat_kp=NOM["bat_kp"], soc0=1.0),
           dict(tau_up=0.0525, tau_down=0.0675, mass=0.0306 * 0.95, Ixx=1.45e-5 * 0.7, Iyy=1.45e-5 * 0.7,
                bat_r_int=0.15, bat_kp=NOM["bat_kp"], soc0=1.0)]


def true_hover_u16(tp, tm=0.12):
    return tp["mass"] * tp["g"] * 65535.0 / (tm * tp["thrust_scale"] * sum(tp[f"mscale{i}"] for i in range(1, 5)))


def c3c4(seeds):
    errs = {"hover": [], "tau_up": [], "tau_down": [], "rise": [], "t50": []}
    for s in seeds:
        c4 = fly_synthetic(c4_thrust_steps(), n=2, seed=s, overrides=PERTURB)
        c3 = fly_synthetic(c3_attitude_steps(), n=2, seed=s, overrides=PERTURB)
        for i in range(2):
            tp = c4[i].meta["true_params"]
            r = fit.fit_hover_thrust([c4[i]])
            errs["hover"].append(r["u_hover"] / true_hover_u16(tp) - 1 if r["ok"] else np.nan)
            m = fit.fit_motor_tau([c4[i]])
            errs["tau_up"].append(m["tau_up"] / tp["tau_up"] - 1 if m["ok"] else np.nan)
            errs["tau_down"].append(m["tau_down"] / tp["tau_down"] - 1 if m["ok"] else np.nan)
            meas = summarize_steps(attitude_steps(c3[i]))
            true = summarize_steps(attitude_steps(c3[i], "truth"))
            for ch in ("roll", "pitch"):
                errs["rise"].append(meas[ch]["rise_10_90"] / true[ch]["rise_10_90"] - 1)
                errs["t50"].append(meas[ch]["t50"] / true[ch]["t50"] - 1)
    return errs


def drift(seeds, per_height, overrides):
    res = []
    for s in seeds:
        logs = []
        for j, h in enumerate((0.5, 1.0, 2.0)):
            logs += fly_synthetic(c1_hover(h), n=per_height, seed=s * 10 + j, overrides=overrides)
        r = fit.fit_drift(logs)
        res.append((r["est_vel_sigma"], r["ci95"]))
    return res


def report(name, e, tol):
    e = np.asarray(e, float)
    ok = np.abs(e) <= tol
    print(f"  {name:9s} n {e.size:3d}  mean {100 * np.nanmean(e):+6.1f} %  sd {100 * np.nanstd(e):5.1f} %  "
          f"max|err| {100 * np.nanmax(np.abs(e)):5.1f} %  pass(+-{100 * tol:.0f} %) {ok.mean():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    print("C3/C4 recovery, fresh seeds 7001..")
    e = c3c4(range(7001, 7001 + a.seeds))
    report("hover", e["hover"], 0.02)
    report("tau_up", e["tau_up"], 0.15)
    report("tau_down", e["tau_down"], 0.15)
    report("rise", e["rise"], 0.15)
    report("t50", e["t50"], 0.15)
    print(f"  [{time.time() - t0:.0f} s]")
    for per_h in (8, 4):
        sig = 0.05
        r = drift(range(800 + 10 * per_h, 800 + 10 * per_h + a.seeds), per_h, {"est_vel_sigma": sig})
        e = np.array([x[0] / sig - 1 for x in r])
        cover = np.mean([x[1][0] < sig < x[1][1] for x in r])
        print(f"drift, {3 * per_h} C1 flights, sigma {sig}, tau 0.2 (= fit structure):")
        report("sigma", e, 0.30)
        print(f"  CI95 coverage {cover:.2f}  [{time.time() - t0:.0f} s]")
    # probe (a): true tau 1.0 s, sigma chosen for equal sigma*sqrt(tau)
    tau_t = 1.0
    sig_t = 0.05 * math.sqrt(0.2 / tau_t)
    r = drift(range(990, 990 + a.seeds), 8, {"est_vel_sigma": sig_t, "est_vel_tau": tau_t})
    e = np.array([x[0] / 0.05 - 1 for x in r])
    print(f"drift probe: truth OU tau {tau_t} s, sigma {sig_t:.4f} (sigma*sqrt(tau) as 0.05 @ 0.2 s), 24 flights:")
    report("sig*rt", e, 0.30)
    print(f"[{time.time() - t0:.0f} s total]")


if __name__ == "__main__":
    main()
