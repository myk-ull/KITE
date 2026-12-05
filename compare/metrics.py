"""Metrics for comparing simulator trajectories (common refs format).

Pair metrics (sim A vs sim B on the same manoeuvre), on B interpolated onto A's time grid over the common interval:
  RMSE of position [m], velocity [m/s], roll/pitch/yaw [deg] (yaw wrapped), attitude (geodesic quaternion angle,
  deg), body rates [deg/s]; max errors; divergence time (first t with |dpos| > 0.1 m / attitude error > 10 deg);
  normalised open-loop errors: max|dpos| / max displacement of B from its constant-velocity extrapolation (floor
  1 cm) and max attitude error / max rotation of B from its initial attitude (floor 1 deg).
Single-run metrics: step-response rise time (10-90 %), overshoot, settling time (2 % band), steady-state error,
  mean vertical acceleration, hover-thrust estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DIV_POS = 0.1   # m
DIV_ATT = 10.0  # deg


def load(path) -> dict:
    d = np.load(path, allow_pickle=False)
    out = {k: np.asarray(d[k]) for k in d.files if k != "meta"}
    out["meta"] = json.loads(str(d["meta"])) if "meta" in d.files else {}
    q = out["quat"] / np.linalg.norm(out["quat"], axis=1, keepdims=True)
    out["quat"] = q
    return out


def _interp(t_new, t, y):
    y = np.asarray(y, float)
    if y.ndim == 1:
        return np.interp(t_new, t, y)
    return np.stack([np.interp(t_new, t, y[:, i]) for i in range(y.shape[1])], axis=1)


def _interp_quat(t_new, t, q):
    q = q.copy()
    for i in range(1, len(q)):  # make the quaternion path continuous before componentwise interpolation
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    qi = _interp(t_new, t, q)
    return qi / np.linalg.norm(qi, axis=1, keepdims=True)


def resample(d: dict, t_new) -> dict:
    out = {"t": t_new}
    for k in ("pos", "vel", "omega", "motor", "motor_cmd"):
        if k in d:
            out[k] = _interp(t_new, d["t"], d[k])
    out["quat"] = _interp_quat(t_new, d["t"], d["quat"])
    out["rpy"] = quat_to_rpy(out["quat"])
    return out


def quat_to_rpy(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def att_err_deg(qa, qb):
    dot = np.abs(np.sum(qa * qb, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(dot, 0.0, 1.0)))


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def _rmse(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(np.sum(x * x, axis=-1)))) if x.ndim > 1 else float(np.sqrt(np.mean(x * x)))


def common_grid(a, b, t_end=None, dt=0.001):
    t0 = max(a["t"][0], b["t"][0])
    t1 = min(a["t"][-1], b["t"][-1])
    if t_end is not None:
        t1 = min(t1, t_end)
    n = int(np.floor((t1 - t0) / dt + 1e-9)) + 1
    return t0 + dt * np.arange(n)


def pair_metrics(a: dict, b: dict, t_end=None, z_floor=None) -> dict:
    """a = candidate (e.g. ours), b = reference. Optional z_floor: evaluate only while both are above it."""
    t = common_grid(a, b, t_end)
    A, B = resample(a, t), resample(b, t)
    if z_floor is not None:
        keep = (A["pos"][:, 2] > z_floor) & (B["pos"][:, 2] > z_floor)
        idx = np.argmax(~keep) if not keep.all() else len(t)
        for D in (A, B):
            for k in list(D):
                D[k] = D[k][:max(idx, 2)]
        t = t[:max(idx, 2)]
    dpos = A["pos"] - B["pos"]
    dvel = A["vel"] - B["vel"]
    drpy = np.degrees(A["rpy"] - B["rpy"])
    drpy[:, 2] = wrap_deg(drpy[:, 2])
    datt = att_err_deg(A["quat"], B["quat"])
    domg = np.degrees(A["omega"] - B["omega"])
    epos = np.linalg.norm(dpos, axis=1)

    def first(mask):
        return float(t[np.argmax(mask)] - t[0]) if mask.any() else None

    # normalised open-loop errors
    p0, v0 = B["pos"][0], B["vel"][0]
    disp = B["pos"] - (p0 + np.outer(t - t[0], v0))
    disp_scale = max(float(np.max(np.linalg.norm(disp, axis=1))), 0.01)
    rot_scale = max(float(np.max(att_err_deg(B["quat"], B["quat"][:1]))), 1.0)
    return {
        "T": float(t[-1] - t[0]),
        "rmse_pos": _rmse(dpos), "rmse_vel": _rmse(dvel),
        "rmse_roll": _rmse(drpy[:, 0]), "rmse_pitch": _rmse(drpy[:, 1]), "rmse_yaw": _rmse(drpy[:, 2]),
        "rmse_rpy": _rmse(drpy), "rmse_att": _rmse(datt), "rmse_omega": _rmse(domg),
        "max_pos": float(epos.max()), "max_att": float(datt.max()),
        "div_pos": first(epos > DIV_POS), "div_att": first(datt > DIV_ATT),
        "rel_pos": float(epos.max() / disp_scale), "rel_att": float(datt.max() / rot_scale),
        "disp_scale": disp_scale, "rot_scale": rot_scale,
    }


# ---------------------------------------------------------------------------------------------------------------
def channel(d, name):
    if name == "roll":
        return np.degrees(d["rpy"][:, 0])
    if name == "pitch":
        return np.degrees(d["rpy"][:, 1])
    if name == "yawrate":
        return np.degrees(d["omega"][:, 2])
    if name == "motor_sum":
        s = d["motor"].sum(axis=1)
        return s / s[0]
    raise KeyError(name)


def step_response(d, ch, t0, t1, target, initial):
    t = d["t"]
    if ch == "az":
        m = (t >= t0 + 0.1) & (t <= t1)
        if m.sum() < 3:
            return {}
        az = float(np.polyfit(t[m], d["vel"][m, 2], 1)[0])
        return {"az": az}
    y = channel(d, ch)
    m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    tt, yy = t[m] - t0, y[m]
    if len(tt) < 5:
        return {}
    y0 = float(np.interp(t0, t, y)) if initial is None else float(initial)
    tail = tt >= 0.8 * tt[-1]
    yf = float(np.mean(yy[tail]))
    span = yf - y0
    res = {"final": yf, "y0": y0}
    if target is not None:
        res["ss_err"] = float(target - yf)
    if abs(span) < 1e-9:
        return res
    s = np.sign(span)
    yn = (yy - y0) / span  # normalised 0 -> 1

    def cross(level):
        idx = np.argmax(yn >= level)
        if yn[idx] < level:
            return None
        if idx == 0:
            return float(tt[0])
        x0, x1 = yn[idx - 1], yn[idx]
        return float(tt[idx - 1] + (level - x0) / (x1 - x0) * (tt[idx] - tt[idx - 1]))

    t10, t90 = cross(0.1), cross(0.9)
    res["rise"] = (t90 - t10) if (t10 is not None and t90 is not None) else None
    res["t90"] = t90
    peak = float(np.max(s * (yy - yf)))
    res["overshoot_pct"] = max(0.0, peak / abs(span) * 100.0)
    out = np.abs(yy - yf) > 0.02 * abs(span)
    res["settling"] = float(tt[np.nonzero(out)[0][-1] + 1]) if out.any() and np.nonzero(out)[0][-1] + 1 < len(tt) \
        else (float(tt[-1]) if out.any() else 0.0)
    return res


def run_metrics(d, man) -> dict:
    res = {"steps": []}
    for st in man.steps:
        ch, t0, t1, target, initial = st
        r = step_response(d, ch, t0, t1, target, initial)
        r.update({"channel": ch, "t0": t0, "t1": t1, "target": target})
        res["steps"].append(r)
    if "hover" in man.tags:
        t = d["t"]
        m = t >= 0.3
        az = float(np.polyfit(t[m], d["vel"][m, 2], 1)[0])
        res["hover_az"] = az
        res["hover_dz"] = float(d["pos"][-1, 2] - d["pos"][0, 2])
        res["hover_att_max"] = float(np.max(att_err_deg(d["quat"], d["quat"][:1])))
        if "pwm" in d:
            res["hover_pwm_mean"] = float(np.mean(d["pwm"][m]))
        if "motor" in d:
            res["hover_motor_N"] = float(np.mean(d["motor"][m]))
    return res


def ground_metrics(d) -> dict:
    """Ground-effect descent: min height reached, final height, final vertical velocity."""
    z = d["pos"][:, 2]
    return {"z_min": float(z.min()), "z_end": float(z[-1]), "vz_end": float(d["vel"][-1, 2]),
            "t_zmin": float(d["t"][np.argmin(z)])}
