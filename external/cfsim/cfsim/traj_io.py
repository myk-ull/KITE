"""Common trajectory / command file format shared with refs/refcommon.py (comparison harness).

Command file (.npz): level ("motor"|"setpoint"), dt_cmd, commands (T,4), init_pos, init_vel (world), init_rpy (rad,
ZYX, pitch>0 nose down), init_omega (body rad/s), optional motor_init (4,) N.
  motor level    : per-motor thrust [N], motor order M1 FR, M2 BR, M3 BL, M4 FL
  setpoint level : (roll_deg, pitch_deg, yawrate_deg_s, thrust_u16) = cflib send_setpoint() ARGUMENTS
                   (cflib-caller semantics: +pitch = nose down, +yawrate = clockwise)
Output file (.npz): t (K,), pos, vel (world), quat (wxyz body->world, w>=0), rpy (ZYX rad), omega (body rad/s),
motor (actual per-motor thrust N), motor_cmd (commanded per-motor thrust N), meta (json) + extras.
K = T+1 samples at k*dt_cmd, or every physics tick with --log-substeps.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dynamics import quat_to_rpy


def load_commands(path) -> dict:
    d = np.load(path, allow_pickle=False)
    level = str(d["level"])
    if level not in ("motor", "setpoint"):
        raise SystemExit(f"command file: level must be 'motor' or 'setpoint', got {level!r}")
    cmds = np.asarray(d["commands"], dtype=float)
    if cmds.ndim != 2 or cmds.shape[1] != 4:
        raise SystemExit(f"command file: commands must be (T,4), got {cmds.shape}")

    def v3(k):
        return np.asarray(d[k], float).reshape(3) if k in d else np.zeros(3)
    return dict(level=level, dt_cmd=float(d["dt_cmd"]), commands=cmds, init_pos=v3("init_pos"),
                init_vel=v3("init_vel"), init_rpy=v3("init_rpy"), init_omega=v3("init_omega"),
                motor_init=np.asarray(d["motor_init"], float).reshape(4) if "motor_init" in d else None)


def save_commands(path, level, dt_cmd, commands, init_pos=(0, 0, 0), init_vel=(0, 0, 0), init_rpy=(0, 0, 0),
                  init_omega=(0, 0, 0), motor_init=None):
    kw = dict(level=np.array(level), dt_cmd=np.array(float(dt_cmd)), commands=np.asarray(commands, dtype=float),
              init_pos=np.asarray(init_pos, float), init_vel=np.asarray(init_vel, float),
              init_rpy=np.asarray(init_rpy, float), init_omega=np.asarray(init_omega, float))
    if motor_init is not None:
        kw["motor_init"] = np.asarray(motor_init, float)
    np.savez(path, **kw)


def canonical_quat(q):
    q = np.array(q, dtype=float)
    return q * np.where(q[..., :1] < 0, -1.0, 1.0)


class Recorder:
    KEYS = ("t", "pos", "vel", "quat", "omega", "motor", "motor_cmd")

    def __init__(self):
        self.rows = {k: [] for k in self.KEYS}
        self.extra: dict[str, list] = {}

    def add(self, t, pos, vel, quat, omega, motor, motor_cmd, **extra):
        for k, v in zip(self.KEYS, (t, pos, vel, quat, omega, motor, motor_cmd)):
            self.rows[k].append(np.array(v, float))
        for k, v in extra.items():
            self.extra.setdefault(k, []).append(np.array(v, float))

    def arrays(self) -> dict:
        a = {k: np.asarray(v) for k, v in self.rows.items()}
        a["quat"] = canonical_quat(a["quat"])
        a["rpy"] = quat_to_rpy(a["quat"])
        for k, v in self.extra.items():
            a[k] = np.asarray(v)
        return a

    def save(self, path, meta: dict) -> dict:
        a = self.arrays()
        a["meta"] = np.array(json.dumps(meta, indent=1, default=_json_default))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **a)
        return a


def load_trajectory(path) -> dict:
    d = dict(np.load(path, allow_pickle=False))
    if "meta" in d:
        d["meta"] = json.loads(str(d["meta"]))
    return d


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


FRAMES = {
    "world": "x,y horizontal, z up; adapter: init_pos given in this frame, floor at z = 0",
    "body": "FLU: x forward, y left, z up",
    "quat": "wxyz, body->world, sign-fixed w>=0",
    "rpy": "ZYX Euler (scipy 'xyz' extrinsic), rad; pitch>0 = nose down; firmware legacy pitch = -rpy[1]",
    "omega": "body frame rad/s",
    "motor_order": "M1 front-right(+x,-y), M2 back-right, M3 back-left, M4 front-left; M1/M3 yaw reaction -z",
}
