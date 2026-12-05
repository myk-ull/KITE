"""Replay a calibration flight's exact command stream in cfsim and compare it with the log.

    .venv/bin/python -m calib.replay flights/<dir> [flights/<dir> ...] [--out DIR] [--override JSON]
                                     [--firmware 2026.08] [--export-npz] [--no-plots]

Writes, per flight/drone, ``<out>/<flight>_d<i>_replay.png`` (overlays) and ``<out>/replay_metrics.json``.

What is replayed (cfsim kernel in-process; same initial-state convention and setpoint semantics as
``python -m cfsim.adapter`` -- ``test_calib_replay.py`` checks they are identical):
  * full flight : the whole low-level (policy) phase OPEN LOOP from the logged state at handover, no floor, battery on
                  (SoC matched to the logged pm.vbat). Attitude, thrust and vbat stay comparable for the whole flight
                  because the onboard attitude controller is closed loop in both; POSITION diverges after a few
                  seconds (the laptop position loop is not replayed) and is only plotted for the first 3 s.
  * step windows: every C3/C4 injection from 0.2 s before to 1.0 s after its start, re-initialised from the logged
                  estimate (pos, vel, attitude, gyro rates; rotors at the per-motor thrust of the first command).
``--export-npz`` also writes each window as a refs command file (refs/README.md format) so the same window can be run
through ``python -m cfsim.adapter`` or the reference sims.

Metrics: roll/pitch RMSE log vs replay (full flight and step windows), step-response metrics (t50, 10-90 % rise of
the value reached at the end of the step, gain at the end) for log and replay, hover thrust, vbat RMSE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cfsim import state as st
from cfsim.battery import ocv_np
from cfsim.config import Room, flags_array, resolve_extras
from cfsim.core import MODE_SETPOINT, init_state, run_ticks
from cfsim.dynamics import quat_to_rpy
from cfsim.firmware import DEFAULT_GAINS, firmware_info, fw_consts, rpyt_thrust, thrust_u16_to_newton
from cfsim.params import nominal_params

from .flights import INJ_PITCH, INJ_ROLL, INJ_THRUST
from .logio import PH_POLICY, FlightLog, load_flight, tel_valid

WIN_PRE, WIN_POST = 0.2, 1.0


# ------------------------------------------------------------------------------------------------ engine
def init_from_obs(obs_row, z_rest: float = 0.020) -> dict:
    """Logged telemetry row -> adapter initial state (world = takeoff frame, z = CoM height)."""
    o = np.asarray(obs_row, float)
    return dict(pos=np.array([o[0], o[1], o[2] + z_rest]), vel=o[3:6].copy(),
                rpy=np.radians([o[6], -o[7], o[8]]), omega=np.radians(o[9:12]))


def soc_for_vbat(vbat: float, p_row: dict, thrust_total_n: float) -> float:
    """State of charge at which the cfsim battery model gives terminal voltage ``vbat`` at that total thrust."""
    soc = np.linspace(0.0, 1.0, 2001)
    pm = p_row["bat_kp"] * thrust_total_n
    e = ocv_np(soc, p_row["bat_ocv_offset"])
    b = e - p_row["bat_r_int"] * p_row["bat_i_idle"]
    disc = np.maximum(b * b - 4 * p_row["bat_r_int"] * pm, 0.0)
    v = 0.5 * (b + np.sqrt(disc))
    return float(soc[np.argmin(np.abs(v - vbat))])


def replay(cmds, dt: float, init: dict, overrides=None, extras="none", vbat: float = 3.8,
           firmware: str = "2026.08", motor_init=None, floor: bool = True, soc=None) -> dict:
    """Replay setpoint rows ``cmds`` (T, 4) (cflib caller args, NaN row = no packet) from ``init`` for M parameter
    variants (``overrides``: list of override dicts, default [{}]). Returns arrays (M, T+1, ...) sampled at k*dt:
    t, pos, vel, rpy (FLU rad), omega, thrust_n (total applied), vbat, att_cflib (roll deg, cflib pitch deg)."""
    ovs = overrides if overrides is not None else [{}]
    M = len(ovs)
    p = nominal_params(M)
    for i, o in enumerate(ovs):
        q = nominal_params(1, o)
        p.arr[i] = q.arr[0]
    p.bat_v_fixed = vbat
    if soc is not None:
        p.soc0 = soc
    ex = resolve_extras(extras) if isinstance(extras, str) else resolve_extras({"base": "none", **extras})
    room = Room(walls=False, crash=False, floor=floor)
    flags = flags_array(ex, room)
    fwv = firmware_info(firmware)["version"]
    cmds = np.asarray(cmds, float)
    nsub = int(round(dt * 1000))
    if motor_init is None:
        first = cmds[~np.isnan(cmds).any(1)]
        u0 = first[0, 3] if len(first) else 0.0
        motor_init = np.full(4, float(thrust_u16_to_newton(rpyt_thrust(u0, fwv), fwv)))
    P = p.arr
    z_rest = P[:, 8]
    pos = np.tile(init["pos"], (M, 1))
    S = init_state(P, pos, vel=np.tile(init["vel"], (M, 1)), rpy=np.tile(init["rpy"], (M, 1)),
                   omega=np.tile(init["omega"], (M, 1)), motor_thrust=np.asarray(motor_init, float)[None],
                   landed=floor & (pos[:, 2] <= z_rest), unlocked=True, sp_thrust=0.0,
                   p0=np.column_stack([np.zeros(M), np.zeros(M), z_rest]), psi0=np.zeros(M), flags=flags)
    R = np.arange(M, dtype=np.uint64) * np.uint64(7919) + np.uint64(12345)
    room_arr = room.as_array()
    air, fext, act = np.zeros((M, 3)), np.zeros((M, 3)), np.ones(M, bool)
    fwc = fw_consts(fwv)
    T = len(cmds)
    out = {k: np.zeros((M, T + 1, d)) for k, d in (("pos", 3), ("vel", 3), ("quat", 4), ("omega", 3))}
    out["thrust_n"] = np.zeros((M, T + 1))
    out["vbat"] = np.zeros((M, T + 1))

    def rec(k):
        out["pos"][:, k] = S[:, st.POS:st.POS + 3]
        out["vel"][:, k] = S[:, st.VEL:st.VEL + 3]
        out["quat"][:, k] = S[:, st.QUAT:st.QUAT + 4]
        out["omega"][:, k] = S[:, st.OMEGA:st.OMEGA + 3]
        out["thrust_n"][:, k] = S[:, st.FAPP:st.FAPP + 4].sum(1)
        out["vbat"][:, k] = S[:, st.VTERM]

    for k in range(T):
        rec(k)
        c = np.ascontiguousarray(np.broadcast_to(cmds[k], (M, 4)))
        run_ticks(S, P, R, DEFAULT_GAINS, room_arr, flags, air, fext, MODE_SETPOINT, c, True, nsub, fwc, act, False)
    rec(T)
    out["t"] = np.arange(T + 1) * dt
    out["rpy"] = quat_to_rpy(out["quat"].reshape(-1, 4)).reshape(M, T + 1, 3)
    out["att_cflib"] = np.degrees(out["rpy"][..., :2])          # roll, theta (= cflib pitch sign)
    return out


# ------------------------------------------------------------------------------------------------ step responses
def injection_runs(log: FlightLog, code: int | None = None) -> list[tuple[int, int, int]]:
    """(row_start, row_end_exclusive, code) of every contiguous injection in the log."""
    inj = log.inject
    runs, k = [], 0
    while k < len(inj):
        if inj[k] != 0 and (code is None or inj[k] == code):
            j = k
            while j < len(inj) and inj[j] == inj[k]:
                j += 1
            runs.append((k, j, int(inj[k])))
            k = j
        else:
            k += 1
    return runs


def att_cflib_from_obs(obs) -> np.ndarray:
    """(K, 13) telemetry -> (K, 2) roll deg, pitch deg in cflib-command sign (+ = nose down)."""
    return np.column_stack([obs[:, 6], -obs[:, 7]])


STEP_GRID = np.arange(0.0, 0.7001, 0.005)


def step_curve(t_samples, att, t0, amp, grid=STEP_GRID, a0=None):
    """Response of one attitude step: (delta(tau) = att(t0+tau) - att(t0) on ``grid``, den = amp - att(t0)).
    Normalised by the commanded CHANGE relative to the attitude at the step start (the firmware drives the
    ESTIMATED attitude to ``amp``, so ``a0`` is always taken from the estimate)."""
    a_start = np.interp(t0, t_samples, att)
    a0 = a_start if a0 is None else a0
    return np.interp(t0 + grid, t_samples, att) - a_start, amp - a0


def step_metrics(y, dur: float, grid=STEP_GRID) -> dict:
    """Metrics of a normalised step response over the step [0, dur]:
    rise_10_90 = time from 10 % to 90 % of the PEAK reached during the step (the usual rise time; robust to the
    plateau-then-creep shape of the firmware PID response), t50 = time to 50 % of the commanded change,
    y_end = response at the end of the step, y_peak = peak during the step, t_peak."""
    m = grid <= dur + 1e-9
    g, yy = grid[m], y[m]
    ye = float(np.interp(dur, grid, y))
    ip = int(np.argmax(yy))
    yp = float(yy[ip])

    def cross(level, upto=None):
        i = np.flatnonzero(yy[:upto] >= level)
        if len(i) == 0 or i[0] == 0:
            return np.nan
        j = i[0]
        return float(g[j - 1] + (level - yy[j - 1]) / (yy[j] - yy[j - 1]) * (g[j] - g[j - 1]))

    r = cross(0.9 * yp, ip + 1) - cross(0.1 * yp, ip + 1) if yp > 0.05 else np.nan
    return {"rise_10_90": r, "t50": cross(0.5), "y_end": ye, "y_peak": yp, "t_peak": float(g[ip])}


MIN_STEP_DEG = 3.0


def pooled_curve(delta, den):
    """Least-squares mean normalised response over steps: y = sum(d * delta) / sum(d^2) (big steps weigh more,
    no division by small commanded changes)."""
    delta, den = np.atleast_2d(delta), np.asarray(den, float)
    return (den[:, None] * delta).sum(0) / np.sum(den ** 2)


def attitude_steps(log: FlightLog, source: str = "log") -> dict:
    """Step responses per channel ("roll", "pitch") from the telemetry (``source="log"``) or, for synthetic logs,
    from ground truth (``"truth"``; same normalisation, taken from the estimate). Steps whose commanded change is
    < MIN_STEP_DEG are dropped. Returns {channel: {"delta": (n, G), "den": (n,), "curves": (n, G) per-step
    normalised, "mean": (G,) pooled, "dur": s, "rows": [...]}}."""
    out = {}
    est_att = att_cflib_from_obs(log.obs)
    ok_t = tel_valid(log.obs_t, log.obs[:, 6:8])         # lost packets repeat the previous sample
    for ch, code, col in (("roll", INJ_ROLL, 0), ("pitch", INJ_PITCH, 1)):
        deltas, dens, rows = [], [], []
        for a, b, _ in injection_runs(log, code):
            if a < 1:
                continue
            amp = log.cmd[a, col]
            t0 = log.t[a]
            a0 = np.interp(t0, log.obs_t[ok_t], est_att[ok_t, col])
            if source == "truth":
                dl, den = step_curve(log.t, np.degrees(log.truth["rpy"][:, col]), t0, amp, a0=a0)
            else:
                dl, den = step_curve(log.obs_t[ok_t], est_att[ok_t, col], t0, amp)
            if abs(den) < MIN_STEP_DEG:
                continue
            deltas.append(dl)
            dens.append(den)
            rows.append((a, b))
        if deltas:
            dl, dn = np.array(deltas), np.array(dens)
            out[ch] = {"delta": dl, "den": dn, "curves": dl / dn[:, None], "mean": pooled_curve(dl, dn),
                       "dur": (rows[0][1] - rows[0][0]) * log.dt, "rows": rows}
    return out


def summarize_steps(steps: dict, n_boot: int = 200, seed: int = 0) -> dict:
    """Metrics of the pooled curve + bootstrap SD over steps."""
    res = {}
    rng = np.random.default_rng(seed)
    for ch, d in steps.items():
        y = d["mean"]
        m = step_metrics(y, d["dur"])
        n = len(d["den"])
        boots = []
        for _ in range(n_boot if n > 2 else 0):
            i = rng.integers(0, n, n)
            boots.append(step_metrics(pooled_curve(d["delta"][i], d["den"][i]), d["dur"]))
        for key in ("t50", "rise_10_90", "y_end"):
            m[f"{key}_sd"] = float(np.nanstd([q[key] for q in boots])) if boots else float("nan")
        m["n"] = n
        m["mean_curve"] = y
        res[ch] = m
    return res


def replay_step_windows(log: FlightLog, overrides=None, firmware=None, code_filter=(INJ_ROLL, INJ_PITCH, INJ_THRUST),
                        pre: float = WIN_PRE, post: float = WIN_POST, z_rest: float = 0.020) -> list[dict]:
    """Replay every injection window (M variants each). Returns [{rows, code, t0, out}] (out = replay())."""
    fw = firmware or log.meta.get("firmware", "2026.08")
    dt = log.dt
    res = []
    for a, b, code in injection_runs(log):
        if code not in code_filter:
            continue
        k0 = a - int(round(pre / dt))
        k1 = min(len(log.t), a + int(round(post / dt)))
        if k0 < 1 or np.isnan(log.cmd[k0:k1]).all():
            continue
        # initial state = the telemetry the policy saw at row k0 (sampled at obs_t[k0] <= t[k0])
        init = init_from_obs(log.obs[k0], z_rest)
        out = replay(log.cmd[k0:k1], dt, init, overrides, firmware=fw)
        res.append({"rows": (k0, k1), "inj": (a, b), "code": code, "t_start": float(log.t[k0]), "out": out})
    return res


def replay_attitude_steps(log: FlightLog, overrides=None, firmware=None) -> dict:
    """Step curves of the replayed windows, same normalisation as ``attitude_steps`` (per variant).
    Returns {channel: {"curves": (M, n, G), "dur": s}}."""
    wins = replay_step_windows(log, overrides, firmware, code_filter=(INJ_ROLL, INJ_PITCH))
    out = {}
    for ch, code, col in (("roll", INJ_ROLL, 0), ("pitch", INJ_PITCH, 1)):
        dls, dns = [], []
        dur = None
        for w in wins:
            if w["code"] != code:
                continue
            a, b = w["inj"]
            amp = log.cmd[a, col]
            o = w["out"]
            ts = w["t_start"] + o["t"]
            t0 = log.t[a]
            r = [step_curve(ts, o["att_cflib"][m, :, col], t0, amp) for m in range(o["pos"].shape[0])]
            if abs(r[0][1]) < MIN_STEP_DEG:
                continue
            dls.append([q[0] for q in r])
            dns.append([q[1] for q in r])
            dur = (b - a) * log.dt
        if dls:
            dl = np.transpose(np.array(dls), (1, 0, 2))      # (M, n, G)
            dn = np.array(dns).T                             # (M, n)
            out[ch] = {"delta": dl, "den": dn, "mean": np.array([pooled_curve(dl[m], dn[m]) for m in
                                                                  range(dl.shape[0])]), "dur": dur}
    return out


# ------------------------------------------------------------------------------------------------ full flight
def replay_full(log: FlightLog, overrides=None, firmware=None, z_rest: float = 0.020) -> dict | None:
    """Open-loop replay of the whole policy phase from the state at handover (battery on, no floor)."""
    rows = np.flatnonzero(log.phase == PH_POLICY)
    if len(rows) < 10:
        return None
    k0, k1 = rows[0], rows[-1] + 1
    fw = firmware or log.meta.get("firmware", "2026.08")
    p0 = nominal_params(1, (overrides or [{}])[0]).row(0)
    u = log.cmd[k0:k1, 3]
    u_h = float(np.nanmedian(u))
    soc = soc_for_vbat(float(np.nanmedian(log.obs[k0:k0 + 50, 12])), p0,
                       float(thrust_u16_to_newton(u_h, fw)) * 4.0)
    out = replay(log.cmd[k0:k1], log.dt, init_from_obs(log.obs[k0], z_rest), overrides, extras={"battery": True},
                 firmware=fw, floor=False, soc=soc)
    out["rows"] = (k0, k1)
    out["soc0"] = soc
    return out


def flight_metrics(log: FlightLog, overrides=None, firmware=None) -> dict:
    """All replay metrics of one flight (variant 0)."""
    m = {"flight": log.name, "drone": log.meta.get("drone", 0), "path": log.meta.get("path")}
    full = replay_full(log, overrides, firmware)
    if full is not None:
        k0, k1 = full["rows"]
        t_rep = log.t[k0] + full["t"][:-1]
        att_log = att_cflib_from_obs(log.obs[k0:k1])
        ts_log = log.obs_t[k0:k1]
        ok = tel_valid(ts_log, log.obs[k0:k1, 6:8], log.obs[k0:k1, 12])
        att_rep = np.column_stack([np.interp(ts_log[ok], t_rep, full["att_cflib"][0, :-1, c]) for c in range(2)])
        err = att_log[ok] - att_rep
        m["att_rmse_full_deg"] = {"roll": float(np.sqrt(np.mean(err[:, 0] ** 2))),
                                  "pitch": float(np.sqrt(np.mean(err[:, 1] ** 2)))}
        vb = np.interp(ts_log[ok], t_rep, full["vbat"][0, :-1])
        m["vbat_rmse_v"] = float(np.sqrt(np.mean((log.obs[k0:k1, 12][ok] - vb) ** 2)))
        m["vbat_log_start_end"] = [float(log.obs[k0, 12]), float(log.obs[k1 - 1, 12])]
        m["vbat_sim_start_end"] = [float(full["vbat"][0, 0]), float(full["vbat"][0, -1])]
        m["soc0_matched"] = full["soc0"]
    pm = (log.phase == PH_POLICY) & (log.inject == 0)
    if pm.any():
        m["thrust_cmd_median"] = float(np.nanmedian(log.cmd[pm, 3]))
    steps = attitude_steps(log)
    if steps:
        rs = replay_attitude_steps(log, overrides, firmware)
        m["steps"] = {}
        s_log = summarize_steps(steps)
        for ch in steps:
            d = {"log": {k: v for k, v in s_log[ch].items() if k != "mean_curve"}}
            if ch in rs:
                y = rs[ch]["mean"][0]
                d["sim"] = step_metrics(y, rs[ch]["dur"])
                d["curve_rmse"] = float(np.sqrt(np.mean((s_log[ch]["mean_curve"] - y) ** 2)))
            if log.truth:
                d["truth"] = {k: v for k, v in summarize_steps(attitude_steps(log, "truth"))[ch].items()
                              if k != "mean_curve"}
            m["steps"][ch] = d
    return m


# ------------------------------------------------------------------------------------------------ plots / export
def plot_flight(log: FlightLog, path, overrides=None, firmware=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    full = replay_full(log, overrides, firmware)
    steps = attitude_steps(log)
    rs = replay_attitude_steps(log, overrides, firmware) if steps else {}
    nrow = 3 + (1 if steps else 0)
    fig, ax = plt.subplots(nrow, 2, figsize=(13, 3.0 * nrow), squeeze=False)
    fig.suptitle(f"{log.name} drone {log.meta.get('drone', 0)} - log (telemetry) vs cfsim replay (same commands)")
    if full is not None:
        k0, k1 = full["rows"]
        tl, tr = log.obs_t[k0:k1], log.t[k0] + full["t"]
        att = att_cflib_from_obs(log.obs[k0:k1])
        for c, nm in enumerate(("roll", "pitch (cflib sign)")):
            a = ax[0, c]
            a.plot(tl, att[:, c], lw=0.8, label="log stateEstimate")
            a.plot(tr, full["att_cflib"][0, :, c], lw=0.8, label="cfsim replay")
            a.plot(log.t[k0:k1], log.cmd[k0:k1, c], lw=0.5, alpha=0.6, label="command")
            a.set_ylabel(f"{nm} [deg]")
            a.legend(fontsize=7)
        a = ax[1, 0]
        a.plot(log.t[k0:k1], log.cmd[k0:k1, 3], lw=0.6)
        a.set_ylabel("thrust cmd [u16]")
        a = ax[1, 1]
        a.plot(tl, log.obs[k0:k1, 12], lw=0.8, label="log pm.vbat")
        a.plot(tr, full["vbat"][0], lw=0.8, label=f"cfsim (SoC0 {full['soc0']:.2f})")
        a.set_ylabel("vbat [V]")
        a.legend(fontsize=7)
        n3 = min(len(tr), int(3.0 / log.dt))
        a = ax[2, 0]
        a.plot(tl[:n3], log.obs[k0:k0 + n3, 2], label="log z")
        a.plot(tr[:n3], full["pos"][0, :n3, 2] - 0.02, label="replay z (open loop)")
        a.set_ylabel("z [m] (first 3 s)")
        a.legend(fontsize=7)
    a = ax[2, 1]
    a.plot(log.t, log.obs[:, 0], lw=0.7, label="est x")
    a.plot(log.t, log.obs[:, 1], lw=0.7, label="est y")
    if log.truth:
        a.plot(log.t, log.truth["pos_takeoff"][:, 0], "--", lw=0.7, label="true x")
        a.plot(log.t, log.truth["pos_takeoff"][:, 1], "--", lw=0.7, label="true y")
    a.set_ylabel("position [m]")
    a.legend(fontsize=7)
    if steps:
        for c, ch in enumerate(("roll", "pitch")):
            a = ax[3, c]
            if ch not in steps:
                continue
            for y in steps[ch]["curves"]:
                a.plot(STEP_GRID, y, color="C0", alpha=0.25, lw=0.6)
            a.plot(STEP_GRID, steps[ch]["mean"], color="C0", lw=2, label="log (pooled)")
            if ch in rs:
                a.plot(STEP_GRID, rs[ch]["mean"][0], color="C1", lw=2, label="cfsim replay")
            a.axvline(steps[ch]["dur"], color="k", lw=0.5)
            a.set_xlabel("s after step start")
            a.set_ylabel(f"{ch} response / command")
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def export_windows(log: FlightLog, out_dir, z_rest: float = 0.020) -> list[str]:
    """Write every injection window as a refs/cfsim.adapter command file."""
    from cfsim.traj_io import save_commands
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for j, (a, b, code) in enumerate(injection_runs(log)):
        k0 = a - int(round(WIN_PRE / log.dt))
        k1 = min(len(log.t), a + int(round(WIN_POST / log.dt)))
        if k0 < 1:
            continue
        ini = init_from_obs(log.obs[k0], z_rest)
        p = out_dir / f"{log.name}_d{log.meta.get('drone', 0)}_win{j:02d}_code{code}.npz"
        save_commands(p, "setpoint", log.dt, log.cmd[k0:k1], init_pos=ini["pos"], init_vel=ini["vel"],
                      init_rpy=ini["rpy"], init_omega=ini["omega"])
        paths.append(str(p))
    return paths


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not isinstance(v, np.ndarray) or v.size < 200}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flights", nargs="+")
    ap.add_argument("--out", default=None, help="output dir (default: <first flight dir>/replay)")
    ap.add_argument("--override", default=None, help="cfsim param_overrides JSON for the replay")
    ap.add_argument("--firmware", default=None)
    ap.add_argument("--export-npz", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    ov = [json.loads(a.override)] if a.override else None
    out = Path(a.out or Path(a.flights[0]) / "replay")
    out.mkdir(parents=True, exist_ok=True)
    allm = []
    for f in a.flights:
        for log in load_flight(f):
            m = flight_metrics(log, ov, a.firmware)
            allm.append(m)
            tag = f"{log.name}_d{log.meta.get('drone', 0)}"
            if not a.no_plots:
                plot_flight(log, out / f"{tag}_replay.png", ov, a.firmware)
            if a.export_npz:
                m["exported"] = export_windows(log, out / f"{tag}_windows")
            _print_metrics(m)
    (out / "replay_metrics.json").write_text(json.dumps(_jsonable(allm), indent=1))
    print(f"wrote {out}/replay_metrics.json")
    return 0


def _print_metrics(m):
    print(f"== {m['flight']} drone {m['drone']}  ({m.get('path')})")
    if "att_rmse_full_deg" in m:
        r = m["att_rmse_full_deg"]
        print(f"  attitude RMSE log vs replay (full flight): roll {r['roll']:.2f} deg, pitch {r['pitch']:.2f} deg")
        print(f"  vbat RMSE {m['vbat_rmse_v'] * 1000:.0f} mV; log {m['vbat_log_start_end']} V, "
              f"sim {np.round(m['vbat_sim_start_end'], 3).tolist()} V")
    if "thrust_cmd_median" in m:
        print(f"  median thrust command (no injection) {m['thrust_cmd_median']:.0f}")
    for ch, d in m.get("steps", {}).items():
        lg, sm = d["log"], d.get("sim", {})
        print(f"  {ch} steps (n={lg['n']}): log rise {lg['rise_10_90']:.3f} s (+-{lg['rise_10_90_sd']:.3f}), "
              f"t50 {lg['t50']:.3f} s, gain@end {lg['y_end']:.2f} | sim rise {sm.get('rise_10_90', np.nan):.3f} s,"
              f" t50 {sm.get('t50', np.nan):.3f} s, gain@end {sm.get('y_end', np.nan):.2f} | curve RMSE "
              f"{d.get('curve_rmse', np.nan):.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
