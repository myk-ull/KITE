"""Flow-deck estimator drift budget: analytic + Monte-Carlo (cfsim) per-axis xy drift of the estimate in hover.

Used by fix-sim-ml (2026-12-04, audit-ml M4) to rebalance the OU velocity noise against the new slow velocity-bias
term so the expected 30 s hover drift at 0.5 / 1 / 2 m stays at its previous calibrated level.

    .venv/bin/python -m train.flow_drift              # analytic table (current cfsim.params) + Monte-Carlo
    .venv/bin/python -m train.flow_drift --no-mc      # analytic only

Analytic model (per axis, h-multiplier m(h) = max(1, h/0.5), both terms stationary at t = 0):
  Var[e(T)] = m(h)^2 * ( E[sig_v^2] * f(tau_v, T) + E[sig_b^2] * E_tau_b[ f(tau_b, T) ] )
  f(tau, T) = 2 tau^2 (T/tau - 1 + exp(-T/tau))   (variance of the integral of a unit stationary OU process)
"Population" = RMS over the randomisation ranges; "nominal" = the nominal drone (scale 0 values, initial bias at its
stationary sd). Monte-Carlo: CFEnv default extras + randomisation, air spawn, expert holding (0, 0, h) in the takeoff
frame; drift = change of (estimate - truth)_xy over a 30 s window that starts after 4 s of settling.
"""
from __future__ import annotations

import argparse

import numpy as np

from cfsim.params import PARAM_NOMINAL, PARAM_RAND, PIDX


def ou_int_var(tau, T):
    tau = np.asarray(tau, float)
    return 2.0 * tau ** 2 * (T / tau - 1.0 + np.exp(-T / tau))


def _u_moments(spec, nom):
    """E[x], E[x^2] of a parameter's randomisation (None -> fixed nominal)."""
    if spec is None:
        return nom, nom ** 2
    if spec[0] == "u":
        lo, hi = spec[1], spec[2]
        return (lo + hi) / 2.0, (hi ** 3 - lo ** 3) / (3.0 * (hi - lo))
    raise ValueError(spec)


def analytic(T: float, h: float):
    """(population rms, nominal rms) per axis [m] for the CURRENT cfsim.params."""
    m = max(1.0, h / 0.5)
    sv_nom = PARAM_NOMINAL[PIDX["est_vel_sigma"]]
    tv = PARAM_NOMINAL[PIDX["est_vel_tau"]]
    _, sv2 = _u_moments(PARAM_RAND["est_vel_sigma"], sv_nom)
    var_pop = sv2 * ou_int_var(tv, T)
    var_nom = sv_nom ** 2 * ou_int_var(tv, T)
    if "est_vel_bias_sigma" in PIDX:
        sb_nom = PARAM_NOMINAL[PIDX["est_vel_bias_sigma"]]
        tb_nom = PARAM_NOMINAL[PIDX["est_vel_bias_tau"]]
        _, sb2 = _u_moments(PARAM_RAND["est_vel_bias_sigma"], sb_nom)
        spec = PARAM_RAND["est_vel_bias_tau"]
        tb = np.linspace(spec[1], spec[2], 20001) if spec is not None else np.array([tb_nom])
        var_pop += sb2 * ou_int_var(tb, T).mean()
        var_nom += sb_nom ** 2 * ou_int_var(tb_nom, T)
    return m * np.sqrt(var_pop), m * np.sqrt(var_nom)


def monte_carlo(heights=(0.5, 1.0, 2.0), n=1024, T=30.0, settle=4.0, seed=4242):
    from cfsim.env import CFEnv
    from cfsim.task import truth_takeoff_frame
    from runtime.expert import PositionExpert
    out = {}
    for h in heights:
        env = CFEnv(n, seed=seed, spawn="air", randomize=True, extras="default", drones_per_world=1,
                    drones_on_dongle=2, firmware="2026.08", max_time_s=settle + T + 1.0, auto_reset=False)
        obs = env.reset()
        ex = PositionExpert(n)
        ex.reset()
        tgt = np.tile([0.0, 0.0, h], (n, 1))
        alive = np.ones(n, bool)
        e0 = None
        steps = int(round((settle + T) * env.cmd_hz))
        for k in range(steps):
            obs, _, term, trunc, info = env.step(ex.act(obs, tgt))
            alive &= ~(term | trunc) | (k == steps - 1)
            alive &= info["status"] == 0
            if k + 1 == int(round(settle * env.cmd_hz)):
                e0 = info["truth"]["est_pos"][:, :2] - truth_takeoff_frame(info["truth"])[:, :2]
        e1 = info["truth"]["est_pos"][:, :2] - truth_takeoff_frame(info["truth"])[:, :2]
        d = (e1 - e0)[alive]
        out[h] = (float(np.sqrt(np.mean(d ** 2))), float(np.median(np.abs(d))), int(alive.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mc", action="store_true")
    ap.add_argument("--n", type=int, default=1024)
    a = ap.parse_args()
    print("analytic per-axis drift of the estimate [cm] (population rms | nominal drone)")
    print(f"{'h':>4} " + " ".join(f"{'T=' + str(T) + 's':>15}" for T in (4, 8, 12, 30)))
    for h in (0.5, 1.0, 2.0):
        cells = []
        for T in (4, 8, 12, 30):
            pop, nom = analytic(T, h)
            cells.append(f"{100 * pop:6.1f} | {100 * nom:5.1f}")
        print(f"{h:4.1f} " + " ".join(f"{c:>15}" for c in cells))
    if not a.no_mc:
        print(f"Monte-Carlo (cfsim, {a.n} drones, expert hover, 30 s window): per-axis rms | median |d| [cm]")
        for h, (rms, med, k) in monte_carlo(n=a.n).items():
            print(f"  h={h:.1f} m: {100 * rms:6.1f} | {100 * med:5.1f}   (n={k})")


if __name__ == "__main__":
    main()
