"""Fit cfsim parameters from calibration flight logs. SUGGESTS only: prints ``param_overrides`` and randomisation
ranges next to the current cfsim values; changes nothing.

    .venv/bin/python -m calib.fit flights/<dir> [flights/<dir> ...] [--weight-g 31.2] [--json out.json]
                                  [--no-replay] [--boot 100]
    .venv/bin/python -m calib.fit flights/<C4 dir> --check-expert     # day-1 gate before the first student flight

What each quantity is identified from, and what it CANNOT separate (see docs/deploy.md "Calibration"):

| quantity              | flights      | data used                                   | identifies / confounded with              |
|-----------------------|--------------|---------------------------------------------|-------------------------------------------|
| hover thrust          | any (C1, C4) | mean thrust command in quiet hover > 0.6 m  | mass / thrust_scale ratio only (weigh it) |
| motor tau_up/tau_down | C4 (x2, v2)  | acc.z (30 Hz filtered) vs lagged thrust cmd | + command latency (fitted jointly); 95 %  |
|                       |              |                                             | CI, "not identified" if wider than +-15 % |
|                       |              | fallback without acc.z: stateEstimate.vz    | weak (flagged)                            |
| roll/pitch response   | C3           | stateEstimate roll/pitch around the steps    | rise/t50/gain are model-free; the inertia |
|                       |              |                                             | fit lumps I/arm^2, motor lag and gains    |
| battery R_int         | C4, any      | pm.vbat jumps at thrust steps / takeoff     | only R * bat_kp (electrical W per N)      |
| battery capacity      | C5           | pm.vbat over a long hover                   | only C / bat_kp, and SoC0 vs OCV offset   |
| acc.z noise           | C4           | acc.z in quiet hover (high-passed sd)       | sets the tau CI; >~0.05 g needs C4 v2     |
| Flow-deck drift sigma | C1 10 s+30 s | true pos at END of hover (MARK) - estimate  | only sigma * sqrt(est_vel_tau)            |
|  + slow bias sigma_b  |              | joint MLE, profile-likelihood CIs           | sigma_b at an assumed tau_b (15 s)        |
| expert thrust_base    | C4           | hover thrust vs 41000 and the vz i-limit    | warns > 3 % (audit-ml m6)                 |
| flow velocity scale   | C2           | camera/plumb far point vs estimate          | drift noise                               |
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from numba import njit

from cfsim.battery import ocv_np
from cfsim.firmware import firmware_info, lpf2p_coeffs, thrust_to_vmotor, vmotor_to_thrust
from cfsim.params import PARAM_NOMINAL, PARAM_RAND, PIDX, nominal_params

from .flights import INJ_PITCH, INJ_ROLL, INJ_THRUST
from .logio import PH_GROUND, PH_LAND, PH_POLICY, PH_STOPPED, PH_TAKEOFF, FlightLog, load_flight, tel_valid
from .replay import (attitude_steps, injection_runs, replay_attitude_steps, step_metrics,
                     summarize_steps)

G = 9.81
NOM = {n: float(PARAM_NOMINAL[i]) for n, i in PIDX.items()}
ACC_LPF_HZ = 30.0


def _fw(log: FlightLog) -> str:
    return log.meta.get("firmware", "2026.08")


def cfsim_hover_u16(firmware="2026.08") -> float:
    return float(nominal_params(1).hover_thrust_u16(firmware)[0])


def quiet_mask(log: FlightLog, skip_s: float = 3.0, guard_s: float = 1.5, min_h: float = 0.0) -> np.ndarray:
    """Policy-phase rows at least ``skip_s`` after handover, outside [injection start, end + guard_s], z > min_h."""
    pm = log.phase == PH_POLICY
    m = pm.copy()
    rows = np.flatnonzero(pm)
    if len(rows) == 0:
        return m
    m[rows[0]:rows[0] + int(skip_s / log.dt)] = False
    for a, b, _ in injection_runs(log):
        m[a:min(len(m), b + int(guard_s / log.dt))] = False
    m &= np.isfinite(log.cmd[:, 3]) & (log.obs[:, 2] > min_h)
    return m


# ================================================================================================ hover thrust
def fit_hover_thrust(logs, min_h: float = 0.6, weight_kg: float | None = None) -> dict:
    per, vals, wts = [], [], []
    for log in logs:
        m = quiet_mask(log, min_h=min_h)
        if m.sum() < 200:
            continue
        u = log.cmd[m, 3]
        vb = log.obs[m, 12]
        n_eff = max(2.0, m.sum() * log.dt / 1.0)           # thrust noise correlated over ~1 s
        se = float(u.std() / math.sqrt(n_eff))
        slope = float(np.polyfit(vb, u, 1)[0]) if np.ptp(vb) > 0.05 else float("nan")
        per.append({"flight": log.name, "drone": log.meta.get("drone", 0), "height": float(np.median(log.obs[m, 2])),
                    "u_hover": float(u.mean()), "se": se, "n": int(m.sum()), "du_per_volt": slope,
                    "vbat_range": [float(vb.min()), float(vb.max())]})
        vals.append(u.mean())
        wts.append(1.0 / se ** 2)
    if not per:
        return {"ok": False, "why": "no quiet hover above 0.6 m in these logs"}
    vals, wts = np.array(vals), np.array(wts)
    u = float((vals * wts).sum() / wts.sum())
    se = float(max(1.0 / math.sqrt(wts.sum()), vals.std() / math.sqrt(len(vals)) if len(vals) > 1 else 0.0))
    fw = _fw(logs[0])
    tm = firmware_info(fw)["thrust_max_n"]
    u_nom = cfsim_hover_u16(fw)
    weights = [w for w in [weight_kg] + [lg.measured.get("weight_kg") for lg in logs] if w]
    res = {"ok": True, "u_hover": u, "se": se, "rel_se": se / u, "per_flight": per, "cfsim_nominal": u_nom,
           "firmware": fw,
           "ratio_to_cfsim": u / u_nom, "spread_rel": float(vals.std() / u) if len(vals) > 1 else None}
    if weights:
        mass = float(np.mean(weights))
        ts = mass * G * 65535.0 / (4.0 * tm * u)
        res["suggest"] = {"mass": mass, "thrust_scale": ts}
        res["note"] = "weighed drone: mass from the scale, thrust_scale from the hover thrust"
    else:
        res["suggest"] = {"mass": NOM["mass"] * u / u_nom}
        res["note"] = ("mass and thrust_scale are NOT separable from flight data (only m / thrust_scale); "
                       "suggestion keeps thrust_scale = 1 and scales mass. Weigh the drone (--weight-g) to split.")
    sp = max(res["spread_rel"] or 0.0, 2 * res["rel_se"])
    res["rand_suggest"] = {"thrust_scale": ("x", round(1 - max(0.03, 2 * sp), 3), round(1 + max(0.03, 2 * sp), 3))}
    return res


# ------------------------------------------------------------------------------------------------ expert check (m6)
EXPERT_HOVER_TOL = 0.03     # warn when the measured hover differs from the expert's thrust_base by more than 3 %


def check_expert_hover(hover: dict, gains: dict | None = None, tol: float = EXPERT_HOVER_TOL,
                       n_draws: int = 4000) -> dict:
    """audit-ml m6: the expert's ``thrust_base`` (41000) and its vz integral limit (vel_i_limit z 0.5 -> ki 15 x 0.5
    x 1000 = 7500 u16 of thrust the integrator can add or remove) were sized on cfsim's own hover map. Compare
    them with the hover thrust MEASURED in C4 (``fit_hover_thrust``) before the first student flight.

    Returns the relative difference, the share of the integrator range the hover offset uses, the cfsim training
    distribution of hover thrust (randomised drones, firmware thrust map) and a ``warning`` string when
    |hover / thrust_base - 1| > ``tol`` or the offset uses more than half of the integrator range."""
    from runtime.expert import DEFAULT_GAINS
    from cfsim.params import sample_params
    g = {**DEFAULT_GAINS, **(gains or {})}
    base = float(g["thrust_base"])
    il = g["vel_i_limit"][2] if g["vel_i_limit"] is not None else g["i_limit"]
    i_range = float(g["vel_ki"][2] * il * g["thrust_scale"])
    if not hover.get("ok"):
        return {"ok": False, "why": "no hover thrust measured (fly C4)", "thrust_base": base}
    u = float(hover["u_hover"])
    us = [q["u_hover"] for q in hover.get("per_flight", [])] or [u]
    rel = u / base - 1.0
    use = (u - base) / i_range
    use_worst = max(abs(x - base) for x in us) / i_range
    fw = hover.get("firmware", "2026.08")
    dist = sample_params(np.random.default_rng(12345), n_draws).hover_thrust_u16(fw)
    lo, hi = (float(v) for v in np.percentile(dist, [1, 99]))
    res = {"ok": True, "u_hover": u, "u_hover_range": (float(min(us)), float(max(us))), "thrust_base": base,
           "rel_diff": rel, "vz_i_range_u16": i_range, "i_range_used": use, "i_range_used_worst": use_worst,
           "cfsim_train_hover_p1_p99": (lo, hi), "in_training_range": lo <= u <= hi, "tol": tol}
    msgs = []
    if abs(rel) > tol:
        msgs.append(f"measured hover thrust {u:.0f} differs from the expert's thrust_base {base:.0f} by "
                    f"{100 * rel:+.1f} % (> {100 * tol:.0f} %)")
    if use_worst > 0.5:
        msgs.append(f"the hover offset uses {100 * use_worst:.0f} % of the vz integrator range (+-{i_range:.0f} u16)"
                    + (" -- the expert CANNOT hold altitude" if use_worst >= 1.0 else ""))
    if not res["in_training_range"]:
        msgs.append(f"hover {u:.0f} is outside cfsim's training range of hover thrust [{lo:.0f}, {hi:.0f}] "
                    "(p1-p99): the student has not seen this drone")
    if msgs:
        res["warning"] = ("WARNING (audit-ml m6): " + "; ".join(msgs) + ". Before any student flight: re-check the "
                          "battery/props/weight, and if it persists set PositionExpert(thrust_base="
                          f"{100 * round(u / 100):.0f}) for expert flights"
                          + ("" if res["in_training_range"] else " and treat student results as off-distribution")
                          + " (docs/deploy.md 'Calibration', day-1 order).")
    return res


# ================================================================================================ motor time constant
@njit(cache=True)
def _lag_thrust(tc, uc, te, tau_up, tau_down, delay, lpf, b0, b1, b2, a1, a2, tv, vv, tmax):
    """u16 thrust commands (zero-order hold from tc + delay; NaN = hold) -> firmware battery compensation with its
    100 ms filtered Vbat (stabilizer.c, VBAT_LPF_B = 0.01 @ 1 kHz) against the actual Vbat ``vv`` at ``tv``
    (skipped when tv is empty) -> first-order lag on sqrt(thrust) (tau_up rising, tau_down falling, 1 kHz) ->
    optional lpf2p -> sampled at te (sorted). Output in u16-equivalent thrust units."""
    dt = 0.001
    t = tc[0]
    j = 0
    u = uc[0] if uc[0] == uc[0] else 0.0
    w = math.sqrt(max(u, 0.0))
    y_ss = w * w
    den = b0 + b1 + b2
    d1 = y_ss / den
    d2 = y_ss / den
    out = np.empty(te.size)
    k = 0
    au = 1.0 - math.exp(-dt / tau_up)
    ad = 1.0 - math.exp(-dt / tau_down)
    comp = tv.size > 0
    iv = 0
    v = vv[0] if comp else 0.0
    vf = v
    while k < te.size:
        while j + 1 < tc.size and tc[j + 1] + delay <= t + 1e-12:
            j += 1
            if uc[j] == uc[j]:
                u = max(uc[j], 0.0)
        ua = u
        if comp:
            while iv + 1 < tv.size and tv[iv + 1] <= t + 1e-12:
                iv += 1
                v = vv[iv]
            vf += 0.01 * (v - vf)
            f = u / 65535.0 * tmax
            if f > 1e-4 and vf > 2.0:
                ua = vmotor_to_thrust(thrust_to_vmotor(f) * v / vf) / tmax * 65535.0
        tgt = math.sqrt(max(ua, 0.0))
        w += (tgt - w) * (au if tgt > w else ad)
        x = w * w
        if lpf:
            d0 = x - d1 * a1 - d2 * a2
            y = d0 * b0 + d1 * b1 + d2 * b2
            d2 = d1
            d1 = d0
        else:
            y = x
        t += dt
        while k < te.size and te[k] <= t + 1e-12:
            out[k] = y
            k += 1
    return out


def lag_model(tc, uc, te, tau_up, tau_down, delay=0.0, lpf_hz=ACC_LPF_HZ, vbat_t=None, vbat=None,
              firmware="2026.08"):
    c = lpf2p_coeffs(1000.0, lpf_hz) if lpf_hz else (1.0, 0.0, 0.0, 0.0, 0.0)
    tv = np.ascontiguousarray(vbat_t if vbat_t is not None else np.zeros(0), float)
    vv = np.ascontiguousarray(vbat if vbat is not None else np.zeros(0), float)
    return _lag_thrust(np.ascontiguousarray(tc, float), np.ascontiguousarray(uc, float),
                       np.ascontiguousarray(te, float), tau_up, tau_down, delay, bool(lpf_hz), *c, tv, vv,
                       firmware_info(firmware)["thrust_max_n"])


def _thrust_windows(log, pre=0.3, post=0.9):
    w = []
    for a, b, code in injection_runs(log, INJ_THRUST):
        w.append((log.t[a] - pre, log.t[b - 1] + log.dt + post))
    return w


# ------------------------------------------------------------------------------------------------ acc.z noise
TAU_TOL = 0.15             # plan-deploy.md acceptance #4 (pre-registered): motor tau +-15 %
TAU_SYS_REL = 0.05         # systematic tau error floor: calib.sweep shows a +2..+5 % tau_up bias of the fit (model
                           # structure vs cfsim's motor/estimator), so the CI gets 5 % (1 sd, log) in quadrature


def _moving_avg(y, n):
    """Centred moving average (valid part) and the index offset of its first sample."""
    c = np.concatenate([[0.0], np.cumsum(y)])
    return (c[n:] - c[:-n]) / n, n // 2


def acc_noise(logs, hp_s: float = 0.25, min_seg_s: float = 1.0, guard_s: float = 1.5) -> dict:
    """acc.z noise level in the QUIET HOVER of C4 (and any other flight that logs acc.z): policy-phase rows at least
    3 s after handover and ``guard_s`` away from any injection (``quiet_mask``), z > 0.6 m, in contiguous segments
    of >= ``min_seg_s``. Each segment is high-passed by subtracting a centred ``hp_s`` moving average (removes the
    slow hover dynamics the expert causes); the pooled sd of what is left (corrected for the moving-average's own
    variance reduction) is the white-ish noise floor the tau fit has to see through. Also reports the lag-1
    autocorrelation (the firmware's 30 Hz LPF colours vibration noise at 100 Hz sampling) and the raw sd."""
    num = den = 0.0
    r1n = r1d = 0.0
    raw = []
    nseg, secs, per = 0, 0.0, []
    for lg in logs:
        if "acc.z" not in lg.extra:
            continue
        ts, y = lg.extra["acc.z_t"], lg.extra["acc.z"]
        ok = tel_valid(ts, y)
        qm = quiet_mask(lg, guard_s=guard_s, min_h=0.6)
        qt = np.interp(ts, lg.t, qm.astype(float), left=0.0, right=0.0) > 0.999
        good = ok & qt
        dt = float(np.median(np.diff(ts[ok]))) if ok.sum() > 2 else lg.dt
        n = max(3, int(round(hp_s / dt)) | 1)
        idx = np.flatnonzero(good)
        if len(idx) == 0:
            continue
        # split where the quiet mask ends or the time gap is > 50 ms (invalid / repeated telemetry rows inside a
        # quiet stretch are skipped, they do not end the segment)
        nq = np.concatenate([[0], np.cumsum(~qt)])
        qbreak = (nq[idx[1:] + 1] - nq[idx[:-1] + 1]) > 0
        tgap = np.diff(ts[idx]) > 0.05
        cuts = np.flatnonzero(qbreak | tgap) + 1
        f_num = f_den = 0.0
        for seg in np.split(idx, cuts):
            if len(seg) * dt < min_seg_s or len(seg) <= n:
                continue
            ys = y[seg]
            ma, off = _moving_avg(ys, n)
            r = ys[off:off + len(ma)] - ma
            num += float(r @ r)
            den += len(r) * (1.0 - 1.0 / n)
            f_num += float(r @ r)
            f_den += len(r) * (1.0 - 1.0 / n)
            r1n += float(r[1:] @ r[:-1])
            r1d += float(r @ r)
            raw.append(ys - ys.mean())
            nseg += 1
            secs += len(seg) * dt
        if f_den > 0:
            per.append({"flight": lg.name, "drone": lg.meta.get("drone", 0), "sd_g": math.sqrt(f_num / f_den)})
    if den <= 0:
        return {"ok": False, "why": "no quiet hover with acc.z (fly C4 with acc.z logged)"}
    rho = float(r1n / r1d) if r1d > 0 else 0.0
    # the moving-average residual of an AR(1) noise has lag-1 correlation ~ rho - 1/n: undo that bias
    rho = float(np.clip(rho + 1.0 / n, 0.0, 0.95))
    return {"ok": True, "sd_g": math.sqrt(num / den), "rho1": rho, "raw_sd_g": float(np.concatenate(raw).std()),
            "n_segments": nseg, "seconds": secs, "per_flight": per,
            "note": f"sd of acc.z after removing a {hp_s:.2f} s moving average, quiet hover only"}


# ------------------------------------------------------------------------------------------------ motor time constant
def _tau_data(logs, u_hover, use_acc):
    data = []
    for lg in logs:
        wins = _thrust_windows(lg)
        pm = np.flatnonzero(lg.phase == PH_POLICY)
        tc = lg.t[pm[0] - 100 if pm[0] >= 100 else 0: pm[-1] + 1]
        uc = lg.cmd[pm[0] - 100 if pm[0] >= 100 else 0: pm[-1] + 1, 3]
        uh = u_hover or float(np.nanmedian(lg.cmd[quiet_mask(lg), 3]))
        if use_acc:
            ts, y = lg.extra["acc.z_t"], lg.extra["acc.z"]
        else:
            ts, y = lg.obs_t, lg.obs[:, 5]
        ok = tel_valid(ts, y)
        ts, y = ts[ok], y[ok]
        okz = tel_valid(lg.obs_t, lg.obs[:, 5])
        vz = np.interp(ts, lg.obs_t[okz], lg.obs[okz, 5])
        sel = np.zeros(len(ts), bool)
        win_id = np.full(len(ts), -1)
        for i, (t0, t1) in enumerate(wins):
            m = (ts >= t0) & (ts <= t1)
            sel |= m
            win_id[m] = i
        sel &= (ts > tc[0] + 0.5) & (ts < tc[-1])
        okv = tel_valid(lg.obs_t, lg.obs[:, 12])
        data.append(dict(tc=tc, uc=uc, ts=ts[sel], y=y[sel], vz=vz[sel], uh=uh, win=win_id[sel], nw=len(wins),
                         m=lg.meta.get("weight_kg") or NOM["mass"], tv=lg.obs_t[okv], vv=lg.obs[okv, 12],
                         fw=_fw(lg), lpf=float(lg.meta.get("acc_lpf_hz", ACC_LPF_HZ)) if use_acc else 0.0,
                         w=1.0))
    return data


def _tau_predict(d, x, fit_delay, delay0, compensate):
    tu, td = math.exp(x[0]), math.exp(x[1])
    dl = x[2] if fit_delay else delay0
    lagged = lag_model(d["tc"], d["uc"], d["ts"], tu, td, dl, d["lpf"], d["tv"] if compensate else None, d["vv"],
                       d["fw"])
    drag_g = NOM["drag_z"] / (NOM["mass"] * G)
    return x[4] * lagged / d["uh"] - x[5] * drag_g * d["vz"]      # specific force along body z [g], without bias


def _tau_solve(data, use_acc, fit_delay, delay0, compensate, starts=(0.6, 1.0, 1.6), x_init=None, win_w=None):
    """Least squares for x = log tau_up, log tau_down, latency, acc bias, gain, drag scale. ``win_w``: per data
    block, per-window weights (bootstrap multiplicities); each block is also weighted by its 1/noise (``d["w"]``)."""
    from scipy.optimize import least_squares

    def resid(x):
        rs = []
        for j, d in enumerate(data):
            spec = _tau_predict(d, x, fit_delay, delay0, compensate)
            if use_acc:
                r = d["y"] - (x[3] + spec)
            else:   # integrate (spec - 1) g per window, free initial vz per window (variable projection)
                acc = (spec + x[3] - 1.0) * G
                r = np.empty_like(d["y"])
                for i in range(d["nw"]):
                    m = d["win"] == i
                    if m.sum() < 3:
                        r[m] = 0.0
                        continue
                    tt = d["ts"][m]
                    v = np.concatenate([[0.0], np.cumsum(0.5 * (acc[m][1:] + acc[m][:-1]) * np.diff(tt))])
                    e = d["y"][m] - v
                    r[m] = e - e.mean()
            r = r * d["w"]
            if win_w is not None:
                r = r * np.sqrt(win_w[j][d["win"]])
            rs.append(r)
        return np.concatenate(rs)

    # x = log tau_up, log tau_down, latency, acc bias, gain, drag scale (vertical drag also correlates with the
    # step response: a wrong drag_z biases tau by ~10 %, so it is fitted too)
    x0 = [math.log(NOM["tau_up"]), math.log(NOM["tau_down"]), delay0, 0.0, 1.0, 1.0]
    lo = [math.log(0.01), math.log(0.01), 0.0, -0.3, 0.7, 0.0]
    hi = [math.log(0.5), math.log(0.8), 0.03, 0.3, 1.3, 4.0]
    if not fit_delay:
        lo[2], hi[2] = delay0 - 1e-9, delay0 + 1e-9
    inits = []
    if x_init is not None:
        inits.append(np.clip(np.asarray(x_init, float), np.add(lo, 1e-9), np.subtract(hi, 1e-9)))
    for s in starts:                       # multi-start against local minima in tau
        xs = list(x0)
        xs[0] += math.log(s)
        xs[1] += math.log(s)
        inits.append(xs)
    best = None
    for xs in inits:
        r = least_squares(resid, xs, bounds=(lo, hi), x_scale=[0.3, 0.3, 0.005, 0.01, 0.05, 0.3])
        if best is None or r.cost < best.cost:
            best = r
    return best


def fit_motor_tau(logs, u_hover: float | None = None, fit_delay: bool = True, delay0: float = 0.004,
                  compensate: bool = True, n_boot: int = 40, noise: dict | None = None, seed: int = 0,
                  sys_rel: float = TAU_SYS_REL) -> dict:
    """Fit tau_up, tau_down (+ latency, acc bias, gain, drag scale) from C4 thrust steps. Uses acc.z when logged,
    else the stateEstimate.vz fallback (weakly identified).

    Uncertainty (audit-ml M2): the acc.z noise is MEASURED in C4's quiet hover (``acc_noise``); each flight's
    residuals are weighted by 1/its noise. Two 95 % intervals are computed and the wider one is reported:
      * ``ci95_noise``: Gauss-Newton covariance with the measured noise sd (or the residual rms, if larger: model
        error), inflated for the measured lag-1 autocorrelation, as a log-normal interval;
      * ``ci95_boot``: bootstrap over thrust steps (``n_boot`` resamples of the step windows with replacement,
        refitted from the optimum; percentile interval). It also sees model error and step-to-step variation.
    Both include a systematic floor ``sys_rel`` (1 sd, log scale) in quadrature: on synthetic data the fit has a
    +2..+5 % tau_up bias that neither interval sees. If the half-width exceeds +-15 % (the pre-registered tolerance)
    the estimate is flagged ``identifiable = False``: "not identified at this noise"."""
    c4 = [lg for lg in logs if injection_runs(lg, INJ_THRUST)]
    if not c4:
        return {"ok": False, "why": "no thrust steps (fly C4)"}
    use_acc = all("acc.z" in lg.extra for lg in c4)
    data = _tau_data(c4, u_hover, use_acc)
    nz = None
    if use_acc:
        nz = noise if noise is not None else acc_noise(c4)
        if nz.get("ok"):
            per = {(q["flight"], q["drone"]): q["sd_g"] for q in nz["per_flight"]}
            for d, lg in zip(data, c4):
                sd = per.get((lg.name, lg.meta.get("drone", 0)), nz["sd_g"])
                d["w"] = nz["sd_g"] / max(sd, 1e-4)          # relative weights (1 for a single flight)
    args = (use_acc, fit_delay, delay0, compensate)
    r = _tau_solve(data, *args)
    J = r.jac
    dof = max(1, len(r.fun) - len(r.x))
    s2 = 2 * r.cost / dof
    rms = math.sqrt(s2)
    if use_acc and nz is not None and nz.get("ok"):
        s2n = max(s2, nz["sd_g"] ** 2)
        rho = nz["rho1"]
        infl = math.sqrt((1 + rho) / (1 - rho))
    else:
        s2n = s2
        # residuals are autocorrelated (estimator/vibration noise): inflate by sqrt of the correlation length
        infl = math.sqrt(3.0) if use_acc else math.sqrt(20.0)
    cov = np.linalg.pinv(J.T @ J) * s2n
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0)) * infl
    sd_stat = sd.copy()
    sd[:2] = np.sqrt(sd[:2] ** 2 + sys_rel ** 2)
    tu, td = math.exp(r.x[0]), math.exp(r.x[1])
    ci_noise = {"tau_up": (tu * math.exp(-1.96 * sd[0]), tu * math.exp(1.96 * sd[0])),
                "tau_down": (td * math.exp(-1.96 * sd[1]), td * math.exp(1.96 * sd[1]))}
    res = {"ok": True, "source": "acc.z" if use_acc else "stateEstimate.vz (fallback)",
           "tau_up": tu, "tau_down": td, "tau_up_rel_sd": float(sd[0]), "tau_down_rel_sd": float(sd[1]),
           "tau_rel_sd_stat": {"tau_up": float(sd_stat[0]), "tau_down": float(sd_stat[1])}, "sys_rel": sys_rel,
           "delay": float(r.x[2]), "acc_bias_g": float(r.x[3]), "gain": float(r.x[4]),
           "drag_z_fit": float(r.x[5] * NOM["drag_z"]),
           "n_steps": sum(len(_thrust_windows(lg)) for lg in c4), "rms_resid": rms,
           "acc_noise": nz, "ci95_noise": ci_noise,
           "cfsim": {"tau_up": NOM["tau_up"], "tau_down": NOM["tau_down"]},
           "suggest": {"tau_up": round(tu, 4), "tau_down": round(td, 4)}}
    # bootstrap over steps
    ci_boot = None
    nwin = [d["nw"] for d in data]
    if n_boot and sum(nwin) >= 6:
        rng = np.random.default_rng(seed)
        keys = [(j, i) for j, n in enumerate(nwin) for i in range(n)]
        bt = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(keys), len(keys))
            ww = [np.zeros(n) for n in nwin]
            for p in pick:
                j, i = keys[p]
                ww[j][i] += 1.0
            rb = _tau_solve(data, *args, starts=(), x_init=r.x, win_w=ww)
            bt.append(rb.x[:2])
        bt = np.asarray(bt)
        ci_boot = {}
        for c, name, v in ((0, "tau_up", r.x[0]), (1, "tau_down", r.x[1])):
            lo_b, hi_b = np.percentile(bt[:, c], [2.5, 97.5])       # log scale; widen each side by the floor
            ci_boot[name] = (float(math.exp(v - math.hypot(v - lo_b, 1.96 * sys_rel))),
                             float(math.exp(v + math.hypot(hi_b - v, 1.96 * sys_rel))))
        res["boot_rel_sd"] = {"tau_up": float(np.std(bt[:, 0])), "tau_down": float(np.std(bt[:, 1]))}
    res["ci95_boot"] = ci_boot
    ci, hw = {}, {}
    for k, v in (("tau_up", tu), ("tau_down", td)):
        lo_, hi_ = ci_noise[k]
        if ci_boot is not None:
            lo_, hi_ = min(lo_, ci_boot[k][0]), max(hi_, ci_boot[k][1])
        ci[k] = (float(lo_), float(hi_))
        hw[k] = float(max(1 - lo_ / v, hi_ / v - 1))       # worst-side relative half-width
    res["ci95"] = ci
    res["ci95_rel_halfwidth"] = hw
    res["rand_suggest"] = {name: ("u", round(v * max(0.5, ci[name][0] / v - 0.15), 4),
                                  round(v * (ci[name][1] / v + 0.15), 4))
                           for name, v in (("tau_up", tu), ("tau_down", td))}
    res["identifiable"] = bool(hw["tau_up"] <= TAU_TOL and hw["tau_down"] <= TAU_TOL)
    if not res["identifiable"]:
        lvl = f" ({nz['sd_g']:.3f} g measured)" if nz is not None and nz.get("ok") else ""
        # statistical half-width scales ~ 1/sqrt(steps): steps needed so that it fits next to the systematic floor
        tgt = math.sqrt(max(TAU_TOL ** 2 - (1.96 * sys_rel) ** 2, 1e-6))
        hw_stat = max(max(1.96 * sd_stat[0], 1.96 * sd_stat[1]),
                      max(res.get("boot_rel_sd", {}).get("tau_up", 0.0), res.get("boot_rel_sd", {}).get("tau_down", 0.0))
                      * 1.96)
        n_need = int(math.ceil(res["n_steps"] * (hw_stat / tgt) ** 2))
        res["steps_needed"] = n_need
        res["flag"] = (f"NOT IDENTIFIED AT THIS NOISE{lvl}: 95 % CI half-width tau_up +-{100 * hw['tau_up']:.0f} %, "
                       f"tau_down +-{100 * hw['tau_down']:.0f} % > +-{100 * TAU_TOL:.0f} %; need ~{n_need} steps "
                       f"(have {res['n_steps']}): fly more C4 flights (v2: 24 steps each, fresh pack) and fit them "
                       "together")
    if use_acc and nz is not None and nz.get("ok") and rms > 1.5 * nz["sd_g"]:
        res["model_note"] = (f"residual rms {rms:.3f} g >> quiet-hover noise {nz['sd_g']:.3f} g: the first-order "
                             "sqrt-thrust lag model does not explain the steps; do not trust tau")
    if not use_acc:
        res["note"] = ("no acc.z in the log: fitted from the Kalman vz, whose noise is correlated on the same time "
                       "scale as the motor lag -> weak; re-fly C4 with extra_log_vars acc.z")
    res["gain_note"] = ("gain = measured acc per (thrust/u_hover); != 1 means the hover-thrust estimate or the "
                        "accelerometer scale is off")
    return res


# ================================================================================================ attitude steps
def fit_attitude(logs, tau: dict | None = None, inertia_grid=None, replay: bool = True) -> dict:
    """Model-free step metrics (log) vs cfsim nominal replay of the same windows, plus a 1-D fit of an inertia
    scale (Ixx for roll, Iyy for pitch) with the motor lag fixed (from C4 when given)."""
    c3 = [lg for lg in logs if injection_runs(lg, INJ_ROLL) or injection_runs(lg, INJ_PITCH)]
    if not c3:
        return {"ok": False, "why": "no roll/pitch steps (fly C3)"}
    grid = np.asarray(inertia_grid if inertia_grid is not None else [0.5, 0.7, 0.85, 1.0, 1.2, 1.45, 1.75, 2.1, 2.5])
    res = {"ok": True, "channels": {}}
    for ch, col, iname in (("roll", 0, "Ixx"), ("pitch", 1, "Iyy")):
        deltas, dens, durs = [], [], []
        sim_d, sim_n = [], []
        for lg in c3:
            st = attitude_steps(lg)
            if ch not in st:
                continue
            deltas.append(st[ch]["delta"])
            dens.append(st[ch]["den"])
            durs.append(st[ch]["dur"])
            if replay:
                base = dict(tau or {})
                ovs = [{**base, iname: NOM[iname] * s} for s in grid]
                rs = replay_attitude_steps(lg, ovs, _fw(lg))
                if ch in rs:
                    sim_d.append(rs[ch]["delta"])
                    sim_n.append(rs[ch]["den"])
        if not deltas:
            continue
        dl, dn, dur = np.concatenate(deltas), np.concatenate(dens), durs[0]
        steps = {ch: {"delta": dl, "den": dn, "mean": (dn[:, None] * dl).sum(0) / np.sum(dn ** 2), "dur": dur}}
        m = summarize_steps(steps)[ch]
        y_log = m.pop("mean_curve")
        out = {"log": m}
        if replay and sim_d:
            sd = np.concatenate(sim_d, axis=1)          # (M, n, G)
            sn = np.concatenate(sim_n, axis=1)          # (M, n)
            ysim = (sn[:, :, None] * sd).sum(1) / np.sum(sn ** 2, axis=1)[:, None]
            i_nom = int(np.argmin(np.abs(grid - 1.0)))
            out["cfsim_nominal"] = step_metrics(ysim[i_nom], dur)        # no latency shift
            tg = np.arange(ysim.shape[1]) * 0.005
            g = np.flatnonzero(tg <= dur + 0.2)
            # latency (uplink + 100 Hz estimate hold) is not in the replay: shift the sim curve by L, fitted jointly
            lats = np.arange(0.0, 0.0201, 0.0025)
            sse_l = np.array([[((np.interp(tg[g] - L, tg, ysim[i], left=0.0) - y_log[g]) ** 2).mean()
                               for L in lats] for i in range(len(grid))])
            sse = sse_l.min(1)
            out["latency_fit"] = float(lats[np.argmin(sse_l[int(np.argmin(sse))])])
            out["curve_rmse_nominal"] = float(np.sqrt(sse[i_nom]))
            j = int(np.argmin(sse))
            s_best = float(grid[j])
            if 0 < j < len(grid) - 1:          # parabolic refinement in log(scale)
                x = np.log(grid[j - 1:j + 2])
                c = np.polyfit(x, sse[j - 1:j + 2], 2)
                if c[0] > 0:
                    s_best = float(np.exp(np.clip(-c[1] / (2 * c[0]), x[0], x[2])))
            out["inertia_scale_fit"] = s_best
            out["curve_rmse_best"] = float(np.sqrt(sse.min()))
            out["at_grid_edge"] = j in (0, len(grid) - 1)
            out["suggest"] = {iname: NOM[iname] * s_best}
            out["note"] = ("inertia scale = the cfsim inertia that best reproduces the logged step curves with the "
                           "firmware gains and the given motor lag; it lumps I / arm^2, motor lag and any gain "
                           "difference." + (" AT GRID EDGE: not explainable by inertia alone -> check the "
                                            "firmware PID gains (pid_attitude.*, pid_rate.* in meta)"
                                            if out["at_grid_edge"] else ""))
        res["channels"][ch] = out
    return res


# ================================================================================================ Flow-deck drift
# cfsim error model (cfsim/estimator.py after audit-ml M4, agreed with fix-sim-ml 2026-12-04), per horizontal axis:
#   v_est = v_true(1 + s) + VN + m(h) VB,  m(h) = max(1, h/0.5)
#   VN: OU, tau = est_vel_tau (0.2 s), sd est_vel_sigma * m(h)       -> position error grows like sqrt(T)
#   VB: OU, tau = est_vel_bias_tau (5-30 s), sd est_vel_bias_sigma   -> grows like T for T << tau_b
# Position error e(t) = int_0^t (VN + m VB): for MARK times t_k, t_l (from the start of takeoff)
#   Cov(e_k, e_l) = sigma^2 * 2 tau int_0^min(t_k,t_l) m^2 dt + sigma_b^2 * int_0^t_k int_0^t_l m m exp(-|s-u|/tau_b)
# Several MARKs per flight measure the growth SHAPE (increments); one reading per flight does not (audit-ml M3).
TAU_B_NOM = float(NOM.get("est_vel_bias_tau", 15.0))
DRIFT_TOL = 0.30           # plan-deploy.md acceptance #4 (pre-registered): drift sigma +-30 %
END_SIGMA = 0.02           # camera frame / floor mark under the hovering drone [m]
TAPE_SIGMA = 0.01          # tape on the landing spot [m]


def ou_var_const(sigma, tau, T):
    """Variance of int_0^T x dt for a stationary OU x with sd ``sigma`` and time constant ``tau``."""
    r = np.asarray(T, float) / tau
    return np.asarray(sigma, float) ** 2 * 2 * tau ** 2 * (r - 1 + np.exp(-r))


def _exposure(log: FlightLog, tau: float, h_ref: float = 0.5) -> float:
    """2 tau * integral of max(1, h/h_ref)^2 dt over the airborne part (est z > 3 cm): variance of the position
    error per unit est_vel_sigma^2 under the cfsim OU drift model (T >> tau)."""
    h = log.obs[:, 2]
    air = (h > 0.03) & np.isin(log.phase, (PH_TAKEOFF, PH_POLICY, PH_LAND))
    mult = np.maximum(1.0, h / h_ref) ** 2
    return float(2 * tau * np.sum(mult[air]) * log.dt)


def _bias_cov(m_blocks, dt_b, tau_b, idx):
    """int_0^{t_k} int_0^{t_l} m m exp(-|s-u|/tau_b) for block end indices ``idx`` (piecewise-constant m)."""
    m = np.asarray(m_blocks, float)
    if not np.isfinite(tau_b):
        c = np.cumsum(m) * dt_b
        v = c[np.asarray(idx) - 1]
        return np.outer(v, v)
    k = np.arange(m.size)
    K = np.exp(-np.abs(k[:, None] - k[None, :]) * dt_b / tau_b) * dt_b ** 2
    np.fill_diagonal(K, float(ou_var_const(1.0, tau_b, dt_b)))
    cs = np.cumsum(np.cumsum(m[:, None] * K * m[None, :], 0), 1)
    ii = np.asarray(idx) - 1
    return cs[np.ix_(ii, ii)]


def _bias_exposure(m_blocks, dt_b, tau_b):
    """int int m(s) m(t) exp(-|s-t|/tau_b) ds dt over the whole block sequence."""
    if len(m_blocks) == 0:
        return 0.0
    return float(_bias_cov(m_blocks, dt_b, tau_b, [len(m_blocks)])[0, 0])


def _spec_of(lg):
    from .flights import FlightSpec
    sp = lg.meta.get("spec") or lg.meta.get("calib_spec") or {}
    try:
        return FlightSpec(**{k: v for k, v in sp.items() if k in FlightSpec.__dataclass_fields__})
    except TypeError:
        return None


def drift_samples(logs, tau: float = NOM["est_vel_tau"], flights=("C1",), tau_b: float = TAU_B_NOM,
                  end_sigma: float = END_SIGMA, tape_sigma: float = TAPE_SIGMA, block_s: float = 0.1,
                  allow_landing: bool = True, last_mark_only: bool = False) -> list[dict]:
    """One sample per flight and axis: the errors e_k = TRUE position - estimate at each C1 MARK the user read
    (``mark{k}_x_m`` / ``_y_m``: camera frame or floor mark under the HOVERING drone; estimate averaged over the
    same +-0.5 s), relative to the estimate at the start of takeoff (Kalman reset), plus the model covariance
    pieces ``CA`` (per sigma^2) and ``CB`` (per sigma_b^2). Flights with only a landing-spot tape (old protocol) are
    used when ``allow_landing``, flagged ``source = "landing"``: they include touchdown and the flow-blind last ~8 cm
    (audit-ml M3)."""
    from .flights import mark_windows
    out = []
    for lg in logs:
        if flights and lg.name not in flights:
            continue
        meas = lg.measured
        spec = _spec_of(lg)
        pm = np.flatnonzero(lg.phase == PH_POLICY)
        h = lg.obs[:, 2]
        airborne = (h > 0.03) & np.isin(lg.phase, (PH_TAKEOFF, PH_POLICY, PH_LAND))
        if not airborne.any():
            continue
        tk = np.flatnonzero(lg.phase == PH_TAKEOFF)
        ref = int(tk[0]) if len(tk) else int(np.flatnonzero(airborne)[0])
        mws = mark_windows(spec) if spec is not None else []
        if last_mark_only and mws:
            mws = [(j, w) for j, w in enumerate(mws)][-1:]
        else:
            mws = list(enumerate(mws))
        rows = []           # (k_center, est (2,), meas (x, y))
        if len(pm):
            for j, (t0, t1) in mws:
                mx, my = meas.get(f"mark{j}_x_m"), meas.get(f"mark{j}_y_m")
                if mx is None and my is None:
                    continue
                a = pm[0] + int(round(t0 / lg.dt))
                b = min(len(lg.t), pm[0] + int(round(t1 / lg.dt)))
                rows.append(((a + b) // 2, np.nanmean(lg.obs[a:b, :2], axis=0), (mx, my)))
        source = "mark"
        sd_m = end_sigma
        if not rows and allow_landing and (meas.get("landing_x_m") is not None or
                                           meas.get("landing_y_m") is not None):
            rows = [(int(np.flatnonzero(airborne)[-1]) + 1, lg.obs[-1, :2],
                     (meas.get("landing_x_m"), meas.get("landing_y_m")))]
            source, sd_m = "landing", tape_sigma
        if not rows:
            continue
        k_end = max(r[0] for r in rows)
        air = airborne.copy()
        air[:ref] = False
        air[k_end:] = False
        rows_air = np.flatnonzero(air)
        m = np.maximum(1.0, h[air] / 0.5)
        nb = max(1, int(round(block_s / lg.dt)))
        nblk = int(math.ceil(len(m) / nb))
        mb = np.array([m[i * nb:(i + 1) * nb].mean() for i in range(nblk)])
        cm2 = np.cumsum(m ** 2) * lg.dt
        # per MARK: number of airborne rows up to its centre (sample index) and block index
        ns = [int(np.searchsorted(rows_air, kc)) for kc, _, _ in rows]
        ib = [max(1, int(math.ceil(n_ / nb))) for n_ in ns]
        A_k = np.array([2 * tau * cm2[max(n_ - 1, 0)] for n_ in ns])
        CA = 2 * tau * np.array([[cm2[max(min(a_, b_) - 1, 0)] for b_ in ns] for a_ in ns])
        CB = _bias_cov(mb, block_s, tau_b, ib)
        T_k = [n_ * lg.dt for n_ in ns]
        for col, ax in enumerate("xy"):
            sel = [i for i, r in enumerate(rows) if r[2][col] is not None]
            if not sel:
                continue
            err = np.array([rows[i][2][col] - (rows[i][1][col] - lg.obs[ref, col]) for i in sel])
            out.append({"flight": lg.name, "axis": ax, "err": err, "CA": CA[np.ix_(sel, sel)],
                        "CB": CB[np.ix_(sel, sel)], "A": float(A_k[sel[-1]]), "E": float(A_k[sel[-1]]),
                        "B": float(CB[sel[-1], sel[-1]]), "m_blocks": mb, "ib": [ib[i] for i in sel],
                        "block_s": block_s, "T": [T_k[i] for i in sel], "meas_sd": sd_m, "source": source,
                        "M": float(np.sum(m[:ns[sel[-1]]]) * lg.dt), "airtime": float(T_k[sel[-1]]),
                        "height": float(np.median(h[pm])) if len(pm) else 0.0,
                        "hold_s": float(spec.duration) if spec is not None else None,
                        "drone": lg.meta.get("drone", 0), "path": lg.meta.get("path")})
    return out


def _sigma_mle(err, E, tape):
    """MLE of sigma for err_i ~ N(0, sigma^2 E_i + tape^2) + 95 % profile-likelihood interval (OU-only model)."""
    from scipy.optimize import minimize_scalar
    err, E = np.asarray(err), np.asarray(E)

    def nll(ls):
        v = math.exp(2 * ls) * E + np.asarray(tape) ** 2
        return 0.5 * np.sum(np.log(v) + err ** 2 / v)
    r = minimize_scalar(nll, bounds=(math.log(1e-4), math.log(1.0)), method="bounded")
    best = r.fun
    xs = np.linspace(math.log(1e-4), math.log(1.0), 2000)
    ll = np.array([nll(x) for x in xs])
    inside = xs[ll <= best + 1.92]
    return math.exp(r.x), (math.exp(inside.min()), math.exp(inside.max())), best


_S_GRID = np.exp(np.linspace(math.log(1e-3), math.log(0.3), 201))
_B_GRID = np.concatenate([[0.0], np.exp(np.linspace(math.log(2e-4), math.log(0.06), 200))])


def _nll_grid(samples, CBs=None, s_grid=_S_GRID, b_grid=_B_GRID):
    """Gaussian NLL of all samples on the (sigma, sigma_b) grid, shape (len(s_grid), len(b_grid)). Samples are
    grouped by their number of MARKs and evaluated in batches."""
    L = np.zeros((len(s_grid), len(b_grid)))
    groups: dict[int, list] = {}
    for i, q in enumerate(samples):
        groups.setdefault(len(q["err"]), []).append(i)
    b2 = (b_grid ** 2)[:, None, None, None]
    for K, ids in groups.items():
        E = np.stack([samples[i]["err"] for i in ids])                       # (N, K)
        CA = np.stack([samples[i]["CA"] for i in ids])                       # (N, K, K)
        CB = np.stack([(CBs[i] if CBs is not None else samples[i]["CB"]) for i in ids])
        MV = np.eye(K)[None] * np.array([samples[i]["meas_sd"] ** 2 for i in ids])[:, None, None]
        for a, s in enumerate(s_grid):
            C = s * s * CA[None] + b2 * CB[None] + MV[None]                  # (G_b, N, K, K)
            sign, logdet = np.linalg.slogdet(C)
            x = np.linalg.solve(C, np.broadcast_to(E[None, :, :, None], C.shape[:-1] + (1,)))[..., 0]
            L[a] += 0.5 * np.sum(logdet + np.sum(E[None] * x, axis=-1), axis=1)
    return L


def _ci_from_profile(grid, prof, thr):
    ok = np.flatnonzero(prof <= thr)
    return float(grid[ok.min()]), float(grid[ok.max()])


def _joint_fit(samples, CBs=None):
    L = _nll_grid(samples, CBs)
    i, j = np.unravel_index(np.argmin(L), L.shape)
    best = float(L[i, j])
    thr = best + 1.92                    # 95 % profile likelihood (chi2_1 / 2)
    return {"sigma": float(_S_GRID[i]), "sigma_b": float(_B_GRID[j]), "nll": best,
            "ci_s": _ci_from_profile(_S_GRID, L.min(1), thr), "ci_b": _ci_from_profile(_B_GRID, L.min(0), thr),
            "nll_no_bias": float(L[:, 0].min()), "sigma_no_bias": float(_S_GRID[int(np.argmin(L[:, 0]))]),
            "L": L, "thr": thr}


def fit_drift(logs, tau: float = NOM["est_vel_tau"], tape_sigma: float = TAPE_SIGMA, flights=("C1",),
              tau_b: float = TAU_B_NOM, end_sigma: float = END_SIGMA, last_mark_only: bool = False) -> dict:
    """Joint MLE of the OU drift sigma (est_vel_sigma, tau fixed 0.2 s) and the slow bias sigma_b
    (est_vel_bias_sigma, tau_b fixed at cfsim's nominal 15 s; sensitivity to 5 / 30 s / constant reported) from the
    C1 MARK readings (true position of the hovering drone at 4 s, 12 s and the end of 10 s and 30 s hovers), with
    95 % profile-likelihood intervals (grid). Also: likelihood-ratio test for a bias, the predicted per-axis drift
    RMS at 4 / 12 / 30 s (h = 1 m) with profile intervals -- the number the fly-to-target accuracy depends on --
    and the old OU-only fit on the last reading of each flight, for comparison."""
    from scipy.stats import chi2
    s = drift_samples(logs, tau, flights, tau_b=tau_b, end_sigma=end_sigma, tape_sigma=tape_sigma,
                      last_mark_only=last_mark_only)
    if len(s) < 2:
        return {"ok": False, "why": "no MARK (or landing) measurements (fly C1 and enter them)"}
    J = _joint_fit(s)
    sig, sb = J["sigma"], J["sigma_b"]
    d_nll = max(0.0, J["nll_no_bias"] - J["nll"])
    p = float(0.5 * chi2.sf(2 * d_nll, 1)) if d_nll > 0 else 1.0       # boundary LR test (sigma_b = 0)
    srcs = sorted({q["source"] for q in s})
    durs = sorted({round(q["hold_s"]) for q in s if q["hold_s"] is not None})
    n_read = int(sum(len(q["err"]) for q in s))
    res = {"ok": True, "est_vel_sigma": sig, "ci95": J["ci_s"], "est_vel_bias_sigma": sb, "ci95_bias": J["ci_b"],
           "tau_assumed": tau, "tau_b_assumed": tau_b, "n_samples": len(s), "n_readings": n_read,
           "sources": srcs, "hold_durations": durs,
           "cfsim": NOM["est_vel_sigma"], "cfsim_bias": NOM.get("est_vel_bias_sigma"), "samples": s,
           "bias_test": {"delta_nll": d_nll, "p_value": p, "sigma_if_no_bias": J["sigma_no_bias"]},
           "note": ("identifies sigma*sqrt(tau) and sigma_b at the assumed tau_b; reported at tau 0.2 s / tau_b "
                    f"{tau_b:g} s")}
    if "landing" in srcs:
        res["warning_landing"] = ("some samples are LANDING-spot tapes (old protocol): they include touchdown skid "
                                  "and the flow-blind last ~8 cm -> drift overestimated; read the true position of "
                                  "the hovering drone at the MARKs instead")
    if n_read <= len(s) and len(durs) < 2:
        res["warning_durations"] = ("one reading per flight and one hover duration: sigma (sqrt(T) growth) and "
                                    "sigma_b (T growth) are not separable -> read all MARKs, fly 10 s AND 30 s")
    # prediction intervals: the range over the 2-dof 95 % likelihood region (chi2_2(0.95)/2 = 3.0), i.e.
    # simultaneous and conservative. (The 1-dof profile threshold 1.92 under-covered on fresh synthetic seeds:
    # 70 % for the 4 s RMS, 10 seeds, fix-calib 2026-12-04 -- changed post hoc, see plan-fixes.md.)
    L = J["L"]
    inside = L <= J["nll"] + 0.5 * chi2.ppf(0.95, 2)
    m1 = 2.0
    pred, pred_ci = {}, {}
    for T in (4.0, 12.0, 30.0):
        R = m1 * np.sqrt(ou_var_const(_S_GRID, tau, T)[:, None] + ou_var_const(_B_GRID, tau_b, T)[None, :])
        pred[f"{T:.0f}s"] = float(m1 * math.sqrt(ou_var_const(sig, tau, T) + ou_var_const(sb, tau_b, T)))
        pred_ci[f"{T:.0f}s"] = (float(R[inside].min()), float(R[inside].max()))
    res["pred_rms_h1"] = pred
    res["pred_rms_h1_ci95"] = pred_ci
    res["pred_rms_4s"], res["pred_rms_30s"] = pred["4s"], pred["30s"]
    sens = {}
    for tb in (5.0, 30.0, float("inf")):
        CBt = [_bias_cov(q["m_blocks"], q["block_s"], tb, q["ib"]) for q in s]
        Jt = _joint_fit(s, CBt)
        vb4 = ou_var_const(Jt["sigma_b"], tb, 4.0) if np.isfinite(tb) else (Jt["sigma_b"] * 4.0) ** 2
        sens["const" if not np.isfinite(tb) else f"{tb:g}"] = {
            "sigma": Jt["sigma"], "sigma_b": Jt["sigma_b"], "nll": Jt["nll"],
            "pred_rms_h1_4s": float(m1 * math.sqrt(ou_var_const(Jt["sigma"], tau, 4.0) + vb4))}
    res["tau_b_sensitivity"] = sens
    # old OU-only fit on the last reading of each flight (what calib.fit did before audit-ml M3), for comparison
    so, cio, _ = _sigma_mle([q["err"][-1] for q in s], [q["A"] for q in s], np.array([q["meas_sd"] for q in s]))
    res["ou_only"] = {"est_vel_sigma": so, "ci95": cio,
                      "pred_rms_h1_4s": float(m1 * math.sqrt(ou_var_const(so, tau, 4.0)))}
    hs = np.array([q["height"] for q in s])
    per = {}
    for h in sorted(set(np.round(hs, 1))):
        idx = np.flatnonzero(np.abs(hs - h) < 0.05)
        if len(idx) >= 4:
            Jh = _joint_fit([s[i] for i in idx])
            per[f"{h:.1f}"] = {"sigma": Jh["sigma"], "ci95": Jh["ci_s"], "sigma_b": Jh["sigma_b"],
                               "ci95_bias": Jh["ci_b"], "n": int(len(idx))}
    res["per_height"] = per
    if len(per) >= 2:
        flat = []
        for q in s:
            T = np.asarray(q["T"])
            ones = np.ones_like(q["m_blocks"])
            flat.append({**q, "CA": 2 * tau * np.minimum.outer(T, T),
                         "CB": _bias_cov(ones, q["block_s"], tau_b, q["ib"])})
        J1 = _joint_fit(flat)
        res["height_model"] = {"nll_multiplier_h/0.5": J["nll"], "nll_no_multiplier": J1["nll"],
                               "preferred": "max(1, h/0.5)" if J["nll"] <= J1["nll"] else "height-independent"}
    # a bias with the SAME sign in every flight (floor texture, takeoff heading) is not in cfsim's zero-mean model
    mean_b = {}
    for ax in "xy":
        qs = [q for q in s if q["axis"] == ax]
        if len(qs) >= 3:
            w = np.array([q["M"] / (sig ** 2 * q["A"] + sb ** 2 * q["B"] + q["meas_sd"] ** 2) for q in qs])
            Ms = np.array([q["M"] for q in qs])
            e = np.array([q["err"][-1] for q in qs])
            b_hat = float(np.sum(w * e) / np.sum(w * Ms))
            se = float(1.0 / math.sqrt(np.sum(w * Ms)))
            mean_b[ax] = {"vel_bias_m_s": b_hat, "se": se, "significant": abs(b_hat) > 3 * se}
    res["mean_bias"] = mean_b
    res["rel_halfwidth_95"] = (J["ci_s"][1] - J["ci_s"][0]) / (2 * sig)
    res["identified_30pct"] = bool(J["ci_s"][0] >= sig * (1 - DRIFT_TOL) and J["ci_s"][1] <= sig * (1 + DRIFT_TOL))
    res["suggest"] = {"est_vel_sigma": round(sig, 4), "est_vel_bias_sigma": round(sb, 4)}
    res["rand_suggest"] = {"est_vel_sigma": ("u", round(J["ci_s"][0], 4), round(J["ci_s"][1], 4)),
                           "est_vel_bias_sigma": ("u", round(J["ci_b"][0], 4), round(J["ci_b"][1], 4))}
    return res


# ================================================================================================ flow scale (C2)
def fit_flow_scale(logs, tau: float = NOM["est_vel_tau"], sigma: float = NOM["est_vel_sigma"]) -> dict:
    """est_vel_scale from C2: estimated vs true displacement home -> far point of each leg,
    (est_far - est_home) = (1 + s) (true_far - true_home) + drift during the leg. Without the home measurement the
    displacement from the takeoff mark is used (includes all drift since takeoff -> much noisier, flagged)."""
    from .flights import FlightSpec, c2_windows
    vals, wts, rows = [], [], []
    for lg in logs:
        if lg.name != "C2":
            continue
        sp = lg.meta.get("spec", {})
        spec = FlightSpec(**{k: v for k, v in sp.items() if k in FlightSpec.__dataclass_fields__})
        pm = np.flatnonzero(lg.phase == PH_POLICY)
        if not len(pm):
            continue
        k0 = pm[0]
        for ax, hw, fw in c2_windows(spec):
            col = 0 if ax == "x" else 1
            far = lg.measured.get(f"far_{ax}_true_m")
            if far is None:
                continue
            home = lg.measured.get(f"home_{ax}_true_m")
            est_far = float(np.nanmean(lg.obs[k0 + int(fw[0] / lg.dt):k0 + int(fw[1] / lg.dt), col]))
            if home is not None:
                est_home = float(np.nanmean(lg.obs[k0 + int(hw[0] / lg.dt):k0 + int(hw[1] / lg.dt), col]))
                k_from = k0 + int(hw[1] / lg.dt)
            else:
                est_home, home, k_from = 0.0, 0.0, 0
            d_true = far - home
            if abs(d_true) < 0.5:
                continue
            s = (est_far - est_home) / d_true - 1.0
            k_to = k0 + int(fw[1] / lg.dt)
            seg = _slice(lg, k_to)
            E = _exposure(seg, tau) - (_exposure(_slice(lg, k_from), tau) if k_from else 0.0)
            sd = math.sqrt(sigma ** 2 * max(E, 0.0) + 2 * 0.02 ** 2) / abs(d_true)
            vals.append(s)
            wts.append(1 / sd ** 2)
            rows.append({"axis": ax, "est_disp": est_far - est_home, "true_disp": d_true, "scale_err": s, "sd": sd,
                         "relative_to_home": lg.measured.get(f"home_{ax}_true_m") is not None})
    if not vals:
        return {"ok": False, "why": "no far-point measurements (C2)"}
    vals, wts = np.array(vals), np.array(wts)
    s = float((vals * wts).sum() / wts.sum())
    sd = float(max(1 / math.sqrt(wts.sum()), vals.std() / math.sqrt(len(vals)) if len(vals) > 2 else 0.0))
    return {"ok": True, "est_vel_scale": s, "sd": sd, "samples": rows, "cfsim": NOM["est_vel_scale"],
            "suggest": {"est_vel_scale": round(s, 4)},
            "rand_suggest": {"est_vel_scale": ("n", round(max(abs(s), 2 * sd, 0.01), 3),
                                               round(2.5 * max(abs(s), 2 * sd, 0.01), 3))}}


def _slice(lg: FlightLog, k: int) -> FlightLog:
    return FlightLog(t=lg.t[:k], cmd=lg.cmd[:k], obs=lg.obs[:k], obs_t=lg.obs_t[:k], target=lg.target[:k],
                     phase=lg.phase[:k], inject=lg.inject[:k], meta=lg.meta)


# ================================================================================================ battery
def thrust_source(lg: FlightLog) -> np.ndarray:
    """Per-row thrust u16 actually commanded to the motors: the sent setpoint; 0 on the ground / stopped / below
    MIN_THRUST; during firmware HL-commander phases (no setpoint sent) the logged ``stabilizer.thrust`` if present,
    else NaN (unknown -> windows touching it are not used). A NaN row inside the policy phase (no packet that step)
    holds the previous value, like the firmware."""
    fw = firmware_info(_fw(lg))
    u = lg.cmd[:, 3].astype(float).copy()
    off = np.isin(lg.phase, (PH_GROUND, PH_STOPPED))
    u[off] = 0.0
    u[np.isfinite(u) & (u < fw["min_thrust"])] = 0.0
    if "stabilizer.thrust" in lg.extra:
        tt, v = lg.extra["stabilizer.thrust_t"], lg.extra["stabilizer.thrust"]
        ok = tel_valid(tt, v)
        miss = ~np.isfinite(u)
        if ok.sum() > 1:
            u[miss] = np.interp(lg.t[miss], tt[ok], v[ok], left=np.nan, right=np.nan)
    pol = lg.phase == PH_POLICY
    for k in np.flatnonzero(pol & ~np.isfinite(u)):
        if k > 0 and pol[k - 1]:
            u[k] = u[k - 1]
    return u


def _current_model(lg: FlightLog, u_hover: float, tau_up: float, tau_down: float, mass: float, ts):
    """Total thrust [N] at times ``ts`` modelled from ``thrust_source`` (NaN where the thrust is unknown)."""
    u = thrust_source(lg)
    known = np.isfinite(u)
    lag = lag_model(lg.t, np.where(known, u, 0.0), ts, tau_up, tau_down, 0.004, 0.0)
    # unknown if any unknown row in the preceding 0.5 s (motor lag memory)
    bad_t = lg.t[~known]
    unk = np.zeros(len(ts), bool)
    if len(bad_t):
        j = np.searchsorted(bad_t, ts, side="right")
        prev = np.where(j > 0, bad_t[np.maximum(j - 1, 0)], -np.inf)
        unk = ts - prev < 0.5
    F = mass * G * lag / u_hover
    F[unk] = np.nan
    return F


def fit_battery_r(logs, u_hover: float | None = None, tau: dict | None = None, mass: float | None = None,
                  win: float = 1.0) -> dict:
    """R_int from pm.vbat jumps when the thrust changes (C4 steps, takeoff, landing): within each window
    vbat = a_j + c_j (t - t_j) - R * I(t), I = I_idle + bat_kp * F / vbat. Linear least squares, shared R."""
    tu = (tau or {}).get("tau_up", NOM["tau_up"])
    td = (tau or {}).get("tau_down", NOM["tau_down"])
    rows_A, rows_y, nwin = [], [], 0
    blocks = []
    for lg in logs:
        uh = u_hover or float(np.nanmedian(lg.cmd[quiet_mask(lg), 3]))
        m_kg = mass or lg.measured.get("weight_kg") or NOM["mass"]
        ok = tel_valid(lg.obs_t, lg.obs[:, 12])
        ts, vb = lg.obs_t[ok], lg.obs[ok, 12]
        F = _current_model(lg, uh, tu, td, m_kg, ts)
        I = NOM["bat_i_idle"] + NOM["bat_kp"] * F / np.maximum(vb, 2.5)
        ph = lg.phase
        tk = np.flatnonzero((ph[:-1] == PH_GROUND) & (ph[1:] == PH_TAKEOFF))
        ld = np.flatnonzero((ph[:-1] != PH_STOPPED) & (ph[1:] == PH_STOPPED))
        events = sorted(set([lg.t[a] for a, b, c in injection_runs(lg, INJ_THRUST)] +
                            [lg.t[k + 1] for k in tk] + [lg.t[k + 1] for k in ld]))
        for te in events:
            m = (ts >= te - win) & (ts <= te + win)
            if m.sum() < 20 or not np.all(np.isfinite(I[m])) or np.ptp(I[m]) < 0.05:
                continue
            blocks.append((ts[m] - te, vb[m], I[m]))
            nwin += 1
    if nwin == 0:
        return {"ok": False, "why": "no thrust transitions with vbat (fly C4; log the ground phase)"}
    nb = len(blocks)
    A = np.zeros((sum(len(b[0]) for b in blocks), 2 * nb + 1))
    y = np.zeros(A.shape[0])
    r0 = 0
    for j, (tt, vb, I) in enumerate(blocks):
        n = len(tt)
        A[r0:r0 + n, 2 * j] = 1.0
        A[r0:r0 + n, 2 * j + 1] = tt
        A[r0:r0 + n, -1] = -I
        y[r0:r0 + n] = vb
        r0 += n
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    res_v = y - A @ x
    s2 = res_v @ res_v / max(1, len(y) - A.shape[1])
    cov = np.linalg.pinv(A.T @ A) * s2
    R = float(x[-1])
    sd = float(math.sqrt(cov[-1, -1]) * math.sqrt(3.0))
    return {"ok": True, "bat_r_int": R, "sd": sd, "n_windows": nwin, "cfsim": NOM["bat_r_int"],
            "suggest": {"bat_r_int": round(R, 3)},
            "rand_suggest": {"bat_r_int": ("u", round(max(0.03, R * 0.7 - 2 * sd), 3), round(R * 1.3 + 2 * sd, 3))},
            "note": ("identifies R_int * bat_kp (sag per watt); R reported for the nominal bat_kp = 24/1.1 W/N and "
                     "the hover-thrust/mass conversion of the thrust command")}


def fit_battery_capacity(logs, R: float | None = None, u_hover: float | None = None, mass: float | None = None,
                         tau: dict | None = None) -> dict:
    """C5: fit SoC at handover and bat_cap_ah to the vbat curve of a long hover (OCV table of cfsim, offset 0)."""
    from scipy.optimize import least_squares
    c5 = [lg for lg in logs if lg.name == "C5"]
    if not c5:
        return {"ok": False, "why": "no C5 flight"}
    R = R if R is not None else NOM["bat_r_int"]
    tu = (tau or {}).get("tau_up", NOM["tau_up"])
    td = (tau or {}).get("tau_down", NOM["tau_down"])
    out = []
    for lg in c5:
        uh = u_hover or float(np.nanmedian(lg.cmd[quiet_mask(lg), 3]))
        m_kg = mass or lg.measured.get("weight_kg") or NOM["mass"]
        ok = tel_valid(lg.obs_t, lg.obs[:, 12])
        ts, vb = lg.obs_t[ok], lg.obs[ok, 12]
        F = _current_model(lg, uh, tu, td, m_kg, ts)
        I = NOM["bat_i_idle"] + NOM["bat_kp"] * F / np.maximum(vb, 2.5)
        I = np.where(np.isfinite(I), I, np.nanmedian(I))   # HL phases without thrust log: hover current
        Q = np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(ts))]) / 3600.0   # Ah
        air = np.nan_to_num(F) > 0.5 * m_kg * G
        if air.sum() < 100:
            continue

        def resid(x):
            soc0, cap = x
            return (ocv_np(soc0 - Q[air] / cap) - R * I[air]) - vb[air]
        r = least_squares(resid, [0.9, NOM["bat_cap_ah"]], bounds=([0.05, 0.05], [1.0, 0.6]))
        J = r.jac
        s2 = 2 * r.cost / max(1, air.sum() - 2)
        try:
            sd = np.sqrt(np.diag(np.linalg.inv(J.T @ J) * s2)) * math.sqrt(30.0)
        except np.linalg.LinAlgError:
            sd = np.full(2, np.nan)
        out.append({"soc0": float(r.x[0]), "bat_cap_ah": float(r.x[1]), "cap_sd": float(sd[1]),
                    "flight_s": float(air.sum() * np.median(np.diff(ts))), "charge_used_ah": float(Q[air][-1] -
                                                                                                    Q[air][0]),
                    "vbat_end": float(vb[air][-1]), "rms_v": float(math.sqrt(2 * r.cost / air.sum()))})
    if not out:
        return {"ok": False, "why": "C5 has no airborne data"}
    cap = float(np.mean([o["bat_cap_ah"] for o in out]))
    return {"ok": True, "bat_cap_ah": cap, "per_flight": out, "cfsim": NOM["bat_cap_ah"], "R_used": R,
            "suggest": {"bat_cap_ah": round(cap, 4)},
            "note": ("identifies capacity / bat_kp (and SoC0 vs bat_ocv_offset are confounded on the flat OCV "
                     "plateau; offset fixed 0). Treat as an effective capacity for the cfsim power model.")}


# ================================================================================================ all
def fit_all(logs, weight_kg=None, replay=True, n_boot: int = 100) -> dict:
    out = {"n_logs": len(logs), "flights": sorted({lg.name for lg in logs})}
    out["hover_thrust"] = fit_hover_thrust(logs, weight_kg=weight_kg)
    out["expert_check"] = check_expert_hover(out["hover_thrust"])
    uh = out["hover_thrust"].get("u_hover") if out["hover_thrust"]["ok"] else None
    mass = weight_kg
    out["motor_tau"] = fit_motor_tau(logs, u_hover=None, n_boot=n_boot)
    tau = ({"tau_up": out["motor_tau"]["tau_up"], "tau_down": out["motor_tau"]["tau_down"]}
           if out["motor_tau"]["ok"] and out["motor_tau"].get("identifiable") else None)
    out["attitude"] = fit_attitude(logs, tau=tau, replay=replay)
    out["drift"] = fit_drift(logs)
    out["flow_scale"] = fit_flow_scale(logs, sigma=out["drift"].get("est_vel_sigma", NOM["est_vel_sigma"]))
    out["battery_r"] = fit_battery_r(logs, tau=tau, mass=mass)
    out["battery_capacity"] = fit_battery_capacity(logs, R=out["battery_r"].get("bat_r_int"), u_hover=uh,
                                                   mass=mass, tau=tau)
    ov = {}
    for k in ("hover_thrust", "motor_tau", "drift", "flow_scale", "battery_r", "battery_capacity"):
        r = out[k]
        if r.get("ok") and (k != "motor_tau" or r.get("identifiable")):
            sg = dict(r.get("suggest", {}))
            if k == "drift":
                if len(r.get("hold_durations", [])) < 2:
                    sg.pop("est_vel_bias_sigma", None)  # not separable from one hover duration
                if not r.get("identified_30pct"):
                    sg = {}                             # sigma vs sigma_b not separated: use pred_rms_h1 instead
            ov.update(sg)
    for ch in out["attitude"].get("channels", {}).values():
        if "suggest" in ch and not ch.get("at_grid_edge"):
            ov.update(ch["suggest"])
    out["suggested_param_overrides"] = {k: float(v) for k, v in ov.items()}
    return out


def _cur_rand(name):
    r = PARAM_RAND.get(name)
    return "fixed" if r is None else f"{r[0]}[{r[1]:.4g}, {r[2]:.4g}]"


def print_report(res: dict, print_fn=print, only_hover: bool = False):
    p = print_fn
    p(f"calib.fit: {res['n_logs']} drone-flights {res['flights']} -- SUGGESTIONS ONLY, nothing is changed")
    p("-" * 110)
    ec = res.get("expert_check", {})
    if ec.get("ok"):
        p(f"expert check (m6) hover {ec['u_hover']:.0f} vs thrust_base {ec['thrust_base']:.0f}: {100 * ec['rel_diff']:+.1f} %"
          f"; vz integrator range used {100 * ec['i_range_used_worst']:.0f} % of +-{ec['vz_i_range_u16']:.0f}; cfsim "
          f"training hover p1-p99 [{ec['cfsim_train_hover_p1_p99'][0]:.0f}, {ec['cfsim_train_hover_p1_p99'][1]:.0f}]")
        if "warning" in ec:
            p("!" * 110)
            p(ec["warning"])
            p("!" * 110)
    h = res["hover_thrust"]
    if h["ok"]:
        p(f"hover thrust      {h['u_hover']:8.0f} u16 (+-{h['se']:.0f}, {100 * h['rel_se']:.2f} %)  cfsim "
          f"{h['cfsim_nominal']:.0f}  ratio {h['ratio_to_cfsim']:.3f}  -> {h['suggest']}")
        p(f"                  {h['note']}")
        for q in h["per_flight"]:
            p(f"                  {q['flight']} d{q['drone']} h={q['height']:.2f} m: {q['u_hover']:.0f} "
              f"(+-{q['se']:.0f}), d(thrust)/d(vbat) {q['du_per_volt']:.0f} /V")
    else:
        p(f"hover thrust      -- {h['why']}")
    if only_hover:
        if not ec.get("warning"):
            p(f"OK: hover within {100 * EXPERT_HOVER_TOL:.0f} % of the expert's thrust_base; go on with the day-1 order")
        return
    m = res["motor_tau"]
    if m["ok"]:
        nz = m.get("acc_noise") or {}
        if nz.get("ok"):
            p(f"acc.z noise       {nz['sd_g']:.3f} g in C4 quiet hover ({nz['seconds']:.0f} s, lag-1 corr {nz['rho1']:.2f}; "
              "synthetic recovery: 0.02 g fine, 0.05 g needs the v2 C4 design, 0.10 g not identified)")
        for k in ("tau_up", "tau_down"):
            lo_, hi_ = m["ci95"][k]
            p(f"motor {k:9s}   {m[k]:.4f} s  95 % CI [{lo_:.4f}, {hi_:.4f}] (+-{100 * m['ci95_rel_halfwidth'][k]:.0f} %)"
              f"  cfsim {NOM[k]}  rand now {_cur_rand(k)} -> suggest {m['rand_suggest'][k]}")
        if not m["identifiable"]:
            p(f"                  ** {m['flag']} **")
        if "model_note" in m:
            p(f"                  ** {m['model_note']} **")
        p(f"                  from {m['source']}, {m['n_steps']} steps; latency {1000 * m['delay']:.1f} ms, gain "
          f"{m['gain']:.3f}, acc bias {m['acc_bias_g']:.3f} g, residual rms {m['rms_resid']:.3f} g"
          + (f"; {m['note']}" if 'note' in m else ""))
    else:
        p(f"motor tau         -- {m['why']}")
    a = res["attitude"]
    if a["ok"]:
        for ch, d in a["channels"].items():
            lg = d["log"]
            p(f"{ch:5s} step resp. rise(10-90 % of peak) {lg['rise_10_90']:.3f} s (+-{lg['rise_10_90_sd']:.3f}), "
              f"t50 {lg['t50']:.3f} s, peak {lg['y_peak']:.2f} @ {lg['t_peak']:.2f} s, gain@end {lg['y_end']:.2f}"
              f" (n={lg['n']})")
            if "cfsim_nominal" in d:
                c = d["cfsim_nominal"]
                p(f"                  cfsim nominal replay: rise {c['rise_10_90']:.3f} s, t50 {c['t50']:.3f} s, "
                  f"peak {c['y_peak']:.2f}, gain@end {c['y_end']:.2f}; curve RMSE {d['curve_rmse_nominal']:.3f}")
                p(f"                  inertia scale fit {d['inertia_scale_fit']:.2f} (curve RMSE "
                  f"{d['curve_rmse_best']:.3f}) -> {d['suggest']}" + ("  ** AT GRID EDGE **" if d["at_grid_edge"]
                                                                       else ""))
        p("                  (Crazyflow's identified model: 0.10 s rise to 82 % of the command; cfsim firmware-PID: "
          "0.32 s to the final value of a long step)")
    else:
        p(f"attitude steps    -- {a['why']}")
    d = res["drift"]
    if d["ok"]:
        p(f"drift sigma (OU)  {d['est_vel_sigma']:.4f} m/s  95 % CI [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}] (tau "
          f"{d['tau_assumed']} s)  cfsim {d['cfsim']}  rand now {_cur_rand('est_vel_sigma')} -> "
          f"{d['rand_suggest']['est_vel_sigma']}")
        p(f"drift bias sigma  {d['est_vel_bias_sigma']:.4f} m/s  95 % CI [{d['ci95_bias'][0]:.4f}, {d['ci95_bias'][1]:.4f}] "
          f"(tau_b {d['tau_b_assumed']:g} s)  cfsim {d['cfsim_bias']}  rand now {_cur_rand('est_vel_bias_sigma')}; "
          f"LR test for a bias p = {d['bias_test']['p_value']:.3f}")
        p(f"                  n={d['n_samples']} flight-axes, {d['n_readings']} readings, sources {d['sources']}, hover durations "
          f"{d['hold_durations']} s")
        pr, pc = d["pred_rms_h1"], d["pred_rms_h1_ci95"]
        p("                  predicted per-axis drift RMS at h=1 m: " + ", ".join(
            f"{k} {100 * v:.1f} cm [{100 * pc[k][0]:.1f}, {100 * pc[k][1]:.1f}]" for k, v in pr.items())
          + f"  (OU-only fit: 4s {100 * d['ou_only']['pred_rms_h1_4s']:.1f} cm)")
        p("                  tau_b sensitivity (4 s RMS at 1 m): " + ", ".join(
            f"tau_b {k}: {100 * v['pred_rms_h1_4s']:.1f} cm" for k, v in d["tau_b_sensitivity"].items()))
        for h_, q in d["per_height"].items():
            p(f"                  h={h_} m: sigma {q['sigma']:.4f} [{q['ci95'][0]:.4f}, {q['ci95'][1]:.4f}], sigma_b "
              f"{q['sigma_b']:.4f} [{q['ci95_bias'][0]:.4f}, {q['ci95_bias'][1]:.4f}] (n={q['n']})")
        if "height_model" in d:
            p(f"                  height multiplier max(1, h/0.5): preferred = {d['height_model']['preferred']}")
        for ax, q in d.get("mean_bias", {}).items():
            if q["significant"]:
                p(f"                  ** same-sign velocity bias on {ax}: {100 * q['vel_bias_m_s']:.1f} cm/s "
                  f"(+-{100 * q['se']:.1f}): not in cfsim's zero-mean model (floor texture / heading?) **")
        for w in ("warning_landing", "warning_durations"):
            if w in d:
                p(f"                  ** {d[w]} **")
        p(f"                  sigma +-30 % (pre-registered) {'identified' if d['identified_30pct'] else 'NOT identified'}"
          f": CI half-width +-{100 * d['rel_halfwidth_95']:.0f} %")
    else:
        p(f"drift sigma       -- {d['why']}")
    f = res["flow_scale"]
    if f["ok"]:
        p(f"flow vel. scale   {f['est_vel_scale']:+.3f} (+-{f['sd']:.3f})  cfsim nominal 0, rand now "
          f"{_cur_rand('est_vel_scale')} -> {f['rand_suggest']}")
    else:
        p(f"flow vel. scale   -- {f['why']}")
    b = res["battery_r"]
    if b["ok"]:
        p(f"battery R_int     {b['bat_r_int']:.3f} ohm (+-{b['sd']:.3f}, {b['n_windows']} windows)  cfsim "
          f"{b['cfsim']}  rand now {_cur_rand('bat_r_int')} -> {b['rand_suggest']}")
        p(f"                  {b['note']}")
    else:
        p(f"battery R_int     -- {b['why']}")
    c = res["battery_capacity"]
    if c["ok"]:
        p(f"battery capacity  {1000 * c['bat_cap_ah']:.0f} mAh (effective)  cfsim {1000 * c['cfsim']:.0f} mAh; "
          f"{c['note']}")
    else:
        p(f"battery capacity  -- {c['why']}")
    p("-" * 110)
    p("suggested param_overrides (CFEnv(param_overrides=...) / cfsim.adapter --override):")
    p("  " + json.dumps({k: round(v, 6) for k, v in res["suggested_param_overrides"].items()}))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flights", nargs="+", help="flight directories (calib or FlightRunner format)")
    ap.add_argument("--weight-g", type=float, default=None, help="measured take-off weight [g]")
    ap.add_argument("--json", default=None, help="write the full result as JSON")
    ap.add_argument("--no-replay", action="store_true", help="skip the cfsim replays (inertia fit)")
    ap.add_argument("--boot", type=int, default=100, help="bootstrap resamples for the motor-tau CI")
    ap.add_argument("--check-expert", action="store_true",
                    help="day-1 gate (audit-ml m6): only the hover thrust vs the expert's thrust_base / vz i-limit; "
                         "exit code 3 on a warning")
    a = ap.parse_args(argv)
    logs = [lg for f in a.flights for lg in load_flight(f)]
    if a.check_expert:
        h = fit_hover_thrust(logs, weight_kg=a.weight_g / 1000 if a.weight_g else None)
        ec = check_expert_hover(h)
        if not ec["ok"]:
            print(f"expert check: {ec['why']}")
            return 2
        print_report({"n_logs": len(logs), "flights": sorted({lg.name for lg in logs}), "expert_check": ec,
                      "hover_thrust": h}, only_hover=True)
        return 3 if "warning" in ec else 0
    res = fit_all(logs, weight_kg=a.weight_g / 1000 if a.weight_g else None, replay=not a.no_replay,
                  n_boot=a.boot)
    print_report(res)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(_jsonable(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
