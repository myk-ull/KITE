"""Private test harness: fly N aircraft with sensors + autopilot in simple constant air.

Constant density/temperature everywhere (pressure varies hydrostatically so the baro altimeter works),
constant uniform wind. Used to tune and test the autopilot independently of the weather module.
Run directly for a report:  .venv/bin/python tests/_harness.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skysim import aircraft as ac  # noqa: E402
from skysim.autopilot import Autopilot, AutopilotGains  # noqa: E402
from skysim.sensors import SensorSuite  # noqa: E402

R_DRY = 287.058


def fly(n=256, seed=0, wind=(0.0, 0.0, 0.0), rho=1.225, temp_k=288.15, t_max=90.0, gains=None,
        randomize_airframe=False, params_overrides=None, icing_rate=0.0, record=False,
        ice_at=None, sensor_config=None):
    """Fly one batch of episodes. ``ice_at=(t, ice)`` forces airframe ice at time t (pitot-blocking test)."""
    rng = np.random.default_rng(seed)
    if randomize_airframe:
        params = ac.sample_aircraft_params(rng, n, params_overrides)
    else:
        params = ac.nominal_params(n, params_overrides)
    wind = np.broadcast_to(np.asarray(wind, float), (n, 3)).copy()

    hdg = rng.uniform(0, 2 * np.pi, n)
    pos0 = np.stack([rng.uniform(-400, 400, n), rng.uniform(-400, 400, n), rng.uniform(60, 150, n)], axis=1)
    v_air0 = 18.0 * np.stack([np.cos(hdg), np.sin(hdg), np.zeros(n)], axis=1)
    marker = np.stack([rng.uniform(-450, 450, n), rng.uniform(-450, 450, n), rng.uniform(30, 200, n)], axis=1)

    rho_a = np.full(n, rho)
    temp_a = np.full(n, temp_k)
    p0 = rho * R_DRY * temp_k
    elev = 44330.77 * (1 - (p0 / 101325.0) ** 0.190263)
    cond = {"qnh_pa": np.full(n, 101325.0), "field_elevation_m": np.full(n, elev)}

    state = ac.init_state(params, pos0, v_air0 + wind, wind, rho_a)
    sens = SensorSuite(n, rng, sensor_config)
    ap = Autopilot(n, gains)

    dt_c, sub = 0.02, 2
    dt = dt_c / sub
    steps = int(round(t_max / dt_c))
    outcome = np.zeros(n, dtype=int)          # 0 running, 1 reached, 2 crashed, 3 oob
    t_done = np.full(n, np.nan)
    min_d = np.full(n, np.inf)
    ever_stalled = np.zeros(n, bool)
    ever_blocked = np.zeros(n, bool)
    traj = []
    for k in range(steps):
        t = k * dt_c
        if ice_at is not None and abs(t - ice_at[0]) < 1e-9:
            state.ice[:] = ice_at[1]
        air = {"pressure_pa": p0 * np.exp(-9.80665 * state.pos[:, 2] / (R_DRY * temp_k)),
               "temp_k": temp_a, "rho": rho_a}
        obs = sens.read(state, air, cond, t, params.pitot_heater, marker)
        action = ap.act(obs, dt_c)
        ever_blocked |= sens.pitot_blocked
        for _ in range(sub):
            p_old = state.pos.copy()
            ac.step(state, params, action, wind, rho_a, temp_a, icing_rate, dt)
            # closest approach of the segment p_old -> p_new to the marker
            seg = state.pos - p_old
            w = marker - p_old
            u = np.clip(np.einsum("ij,ij->i", w, seg) / np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12), 0, 1)
            d = np.linalg.norm(p_old + u[:, None] * seg - marker, axis=1)
            run = outcome == 0
            min_d = np.where(run, np.minimum(min_d, d), min_d)
            ever_stalled |= run & state.stalled
            hit = run & (d <= 10.0)
            crash = run & ~hit & (state.pos[:, 2] <= 0.0)
            oob = run & ~hit & ~crash & (np.any(np.abs(state.pos[:, :2]) > 500.0, axis=1) | (state.pos[:, 2] > 400))
            outcome = np.where(hit, 1, np.where(crash, 2, np.where(oob, 3, outcome)))
            t_done = np.where((hit | crash | oob), t + dt, t_done)
        if record:
            traj.append((state.pos.copy(), dict(ap.debug), state.tas.copy(), state.stalled.copy()))
        if np.all(outcome != 0):
            break
    res = dict(ever_pitot_blocked=ever_blocked, success=np.mean(outcome == 1), crash=np.mean(outcome == 2), oob=np.mean(outcome == 3),
               timeout=np.mean(outcome == 0), stall=np.mean(ever_stalled),
               t_mean=float(np.nanmean(np.where(outcome == 1, t_done, np.nan))) if np.any(outcome == 1) else np.nan,
               outcome=outcome, min_d=min_d, marker=marker, pos0=pos0, hdg0=hdg)
    if record:
        res["traj"] = traj
    return res


def summary(res):
    return (f"success {res['success']*100:5.1f}%  crash {res['crash']*100:4.1f}%  oob {res['oob']*100:4.1f}%  "
            f"timeout {res['timeout']*100:4.1f}%  stall {res['stall']*100:4.1f}%  t_mean {res['t_mean']:.1f}s")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    cases = {
        "calm sea level": {},
        "crosswind 8 m/s": dict(wind=(0.0, 8.0, 0.0)),
        "hot&high rho=0.9": dict(rho=0.9, temp_k=303.15),
        "calm, random airframe": dict(randomize_airframe=True),
        "cold -15C": dict(temp_k=258.15, rho=1.36),
    }
    for name, kw in cases.items():
        t0 = time.time()
        r = fly(n=n, seed=1, **kw)
        print(f"{name:24s} {summary(r)}   ({time.time()-t0:.1f}s)")
