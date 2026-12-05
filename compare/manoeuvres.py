"""Test manoeuvres for the validation harness (command files in the refs/refcommon.py format).

Every manoeuvre is defined RELATIVE TO HOVER, so the same manoeuvre can be generated for a sim with different
mass/gravity (mode "native"):
  * setpoint level: rows (roll_deg, pitch_deg, yawrate_deg_s, thrust_u16) = cflib CALLER values
    (cf.commander.send_setpoint arguments: +pitch = nose down, +yawrate = clockwise), 100 Hz like cflib;
    hover thrust u16_h = m*g/4 / 0.12 N * 65535 (current firmware, battery compensated: linear in force).
  * motor level: per-motor thrust [N] (canonical refs unit), 200 Hz; hover f_h = m*g/4.
All start from hover at rest at z = 1 m (ground-effect manoeuvres at z = 0.3 m), rotors at hover thrust.
Open-loop (motor-level) manoeuvres are short (0.5 s) because open-loop attitude drifts/diverges.

`steps` annotate step responses for metrics.py: (channel, t0, t1, target, initial) where channel is
'roll'/'pitch' [deg, FLU rpy], 'yawrate' [deg/s, body z], 'motor_sum' [N], 'az' [m/s^2].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "refs"))
import refcommon as rc  # noqa: E402

SP_DT = 0.01
MOTOR_DT = 0.005
Z0 = 1.0
Z_GND = 0.3


@dataclass
class Manoeuvre:
    name: str
    level: str                  # "motor" | "setpoint"
    dt: float
    segments: list              # [(duration_s, (a, b, c, d))]; setpoint: (roll, pitch, yawrate, thrust_rel)
    desc: str                   # motor: per-motor thrust relative to hover (1.0 = hover)
    init_z: float = Z0
    steps: list = field(default_factory=list)
    tags: tuple = ()
    eval_t: float | None = None  # evaluation horizon for open-loop metrics (default: whole run)
    rows: np.ndarray | None = None  # explicit relative rows (random manoeuvres) instead of segments

    @property
    def duration(self):
        if self.rows is not None:
            return len(self.rows) * self.dt
        return sum(s[0] for s in self.segments)

    def relative_rows(self) -> np.ndarray:
        if self.rows is not None:
            return self.rows
        out = []
        for dur, vals in self.segments:
            n = int(round(dur / self.dt))
            out.append(np.tile(np.asarray(vals, float), (n, 1)))
        return np.concatenate(out)

    def commands(self, mass: float, g: float) -> np.ndarray:
        rel = self.relative_rows().copy()
        if self.level == "motor":
            return rel * (mass * g / 4.0)
        u_h = hover_u16(mass, g)
        rel[:, 3] = np.clip(np.round(rel[:, 3] * u_h), 0, 65535)
        return rel

    def write(self, path: Path, mass: float, g: float):
        cmds = self.commands(mass, g)
        f_h = mass * g / 4.0
        path.parent.mkdir(parents=True, exist_ok=True)
        rc.save_commands(path, self.level, self.dt, cmds, init_pos=(0.0, 0.0, self.init_z),
                         motor_init=np.full(4, f_h))
        return cmds


def hover_u16(mass, g):
    return mass * g / 4.0 / rc.FW_THRUST_MAX_N * 65535


def _tilt_comp(roll_deg, pitch_deg):
    return 1.0 / (np.cos(np.radians(roll_deg)) * np.cos(np.radians(pitch_deg)))


def _sp_step(name, axis, val, desc):
    rp = [0.0, 0.0]
    rp[axis] = val
    k = _tilt_comp(*rp)
    return Manoeuvre(name, "setpoint", SP_DT,
                     [(0.5, (0, 0, 0, 1.0)), (1.0, (rp[0], rp[1], 0, k)), (1.0, (0, 0, 0, 1.0))], desc,
                     steps=[(("roll", "pitch")[axis], 0.5, 1.5, val, 0.0)], tags=("attitude_step",))


def _sp_doublet(name, axis, val):
    a, b = [0.0, 0.0], [0.0, 0.0]
    a[axis], b[axis] = val, -val
    k = _tilt_comp(val, 0)
    return Manoeuvre(name, "setpoint", SP_DT,
                     [(0.5, (0, 0, 0, 1.0)), (0.3, (*a, 0, k)), (0.3, (*b, 0, k)), (1.4, (0, 0, 0, 1.0))],
                     f"{('roll', 'pitch')[axis]} doublet +/-{val} deg (0.3 s each), tilt-compensated thrust",
                     tags=("doublet",))


def _sp_random(seed=0, T=6.0):
    """Piecewise-constant random setpoints. Thrust is open loop in z on the real drone, so the thrust factor gets a
    weak feedback on a nominal vertical model (a = (k-1) g) to keep the altitude within ~+/-1 m of the start."""
    rng = np.random.default_rng(seed)
    rows, t = [np.tile([0, 0, 0, 1.0], (int(0.5 / SP_DT), 1))], 0.5
    vz = z = 0.0
    while t < T - 1e-9:
        dur = min(rng.uniform(0.15, 0.5), T - t)
        r, p = rng.uniform(-20, 20, 2)
        yr = rng.uniform(-90, 90)
        k = float(np.clip(1.0 + rng.uniform(-0.08, 0.08) - 0.08 * vz - 0.05 * z, 0.88, 1.12))
        n = max(1, int(round(dur / SP_DT)))
        rows.append(np.tile([r, p, yr, k * _tilt_comp(r, p)], (n, 1)))
        a = (k - 1.0) * 9.81
        z += vz * n * SP_DT + 0.5 * a * (n * SP_DT) ** 2
        vz += a * n * SP_DT
        t += n * SP_DT
    return Manoeuvre("sp_random", "setpoint", SP_DT, [], f"aggressive random setpoints (seed {seed}): 0.15-0.5 s "
                     "segments, roll/pitch U[-20,20] deg, yawrate U[-90,90] deg/s, thrust (0.88-1.12)x hover/cos "
                     "(weak nominal altitude feedback)", rows=np.concatenate(rows), tags=("random",))


# ground-effect descent profile (relative thrust): from rest at 0.3 m -> ~0.065 m CoM height without ground effect
GND_PROFILE = [(0.4, 0.94), (0.6, 1.0), (0.4, 1.06), (1.6, 1.0)]


def setpoint_manoeuvres():
    ms = [
        Manoeuvre("sp_hover", "setpoint", SP_DT, [(3.0, (0, 0, 0, 1.0))], "hover 3 s at hover thrust",
                  tags=("hover",)),
        Manoeuvre("sp_thrust_up", "setpoint", SP_DT, [(0.5, (0, 0, 0, 1.0)), (0.6, (0, 0, 0, 1.1)),
                                                      (0.6, (0, 0, 0, 0.9)), (0.3, (0, 0, 0, 1.0))],
                  "thrust step +10% for 0.6 s, then -10% for 0.6 s (brake), then hover",
                  steps=[("az", 0.5, 1.1, None, 0.0)], tags=("thrust_step",)),
        Manoeuvre("sp_thrust_down", "setpoint", SP_DT, [(0.5, (0, 0, 0, 1.0)), (0.6, (0, 0, 0, 0.9)),
                                                        (0.6, (0, 0, 0, 1.1)), (0.3, (0, 0, 0, 1.0))],
                  "thrust step -10% for 0.6 s, then +10% for 0.6 s (brake), then hover",
                  steps=[("az", 0.5, 1.1, None, 0.0)], tags=("thrust_step",)),
        _sp_step("sp_roll_p10", 0, 10.0, "roll step +10 deg for 1 s (thrust / cos), then back to 0"),
        _sp_step("sp_roll_m10", 0, -10.0, "roll step -10 deg for 1 s (thrust / cos), then back to 0"),
        _sp_step("sp_roll_p20", 0, 20.0, "roll step +20 deg for 1 s (thrust / cos), then back to 0"),
        _sp_step("sp_roll_m20", 0, -20.0, "roll step -20 deg for 1 s (thrust / cos), then back to 0"),
        _sp_step("sp_pitch_p10", 1, 10.0, "pitch step +10 deg (cflib: nose down) for 1 s, then back to 0"),
        _sp_step("sp_pitch_m10", 1, -10.0, "pitch step -10 deg (cflib: nose up) for 1 s, then back to 0"),
        Manoeuvre("sp_yawrate_p60", "setpoint", SP_DT, [(0.5, (0, 0, 0, 1.0)), (1.5, (0, 0, 60, 1.0)),
                                                        (1.0, (0, 0, 0, 1.0))],
                  "yawrate +60 deg/s (cflib: clockwise -> body r = -60 deg/s) for 1.5 s",
                  steps=[("yawrate", 0.5, 2.0, -60.0, 0.0)], tags=("yaw_step",)),
        Manoeuvre("sp_yawrate_m60", "setpoint", SP_DT, [(0.5, (0, 0, 0, 1.0)), (1.5, (0, 0, -60, 1.0)),
                                                        (1.0, (0, 0, 0, 1.0))],
                  "yawrate -60 deg/s (counter-clockwise -> body r = +60 deg/s) for 1.5 s",
                  steps=[("yawrate", 0.5, 2.0, 60.0, 0.0)], tags=("yaw_step",)),
        _sp_doublet("sp_roll_doublet", 0, 10.0),
        _sp_doublet("sp_pitch_doublet", 1, 10.0),
        _sp_random(),
        Manoeuvre("sp_ground", "setpoint", SP_DT, [(d, (0, 0, 0, k)) for d, k in GND_PROFILE],
                  "descent into ground effect: from rest at 0.3 m, thrust 0.94/1.0/1.06/1.0 x hover "
                  "(0.4/0.6/0.4/1.6 s) -> ~0.065 m CoM height without ground effect", init_z=Z_GND,
                  tags=("ground",)),
    ]
    return ms


def motor_manoeuvres(seed=1):
    H = (1.0, 1.0, 1.0, 1.0)
    rng = np.random.default_rng(seed)
    agg = [np.tile(H, (int(0.05 / MOTOR_DT), 1))]
    for _ in range(int(0.45 / 0.025)):
        agg.append(np.tile(1.0 + rng.uniform(-0.12, 0.12, 4), (int(round(0.025 / MOTOR_DT)), 1)))
    ms = [
        Manoeuvre("m_hover", "motor", MOTOR_DT, [(2.0, H)], "open-loop hover 2 s (all motors m g / 4)",
                  tags=("hover",)),
        Manoeuvre("m_thrust_up", "motor", MOTOR_DT, [(0.1, H), (0.4, (1.2,) * 4)], "all motors +20% at 0.1 s",
                  steps=[("motor_sum", 0.1, 0.5, 1.2, 1.0), ("az", 0.1, 0.5, None, 0.0)], tags=("thrust_step",)),
        Manoeuvre("m_thrust_down", "motor", MOTOR_DT, [(0.1, H), (0.4, (0.8,) * 4)], "all motors -20% at 0.1 s",
                  steps=[("motor_sum", 0.1, 0.5, 0.8, 1.0), ("az", 0.1, 0.5, None, 0.0)], tags=("thrust_step",)),
        Manoeuvre("m_roll_pulse", "motor", MOTOR_DT, [(0.05, H), (0.05, (0.95, 0.95, 1.05, 1.05)), (0.4, H)],
                  "roll pulse: M3,M4 +5% / M1,M2 -5% for 50 ms (right side down, p > 0)", tags=("pulse",)),
        Manoeuvre("m_pitch_pulse", "motor", MOTOR_DT, [(0.05, H), (0.05, (0.95, 1.05, 1.05, 0.95)), (0.4, H)],
                  "pitch pulse: M2,M3 +5% / M1,M4 -5% for 50 ms (nose down, q > 0)", tags=("pulse",)),
        Manoeuvre("m_yaw_step", "motor", MOTOR_DT, [(0.05, H), (0.45, (0.9, 1.1, 0.9, 1.1))],
                  "yaw torque step: M2,M4 +10% / M1,M3 -10% (r > 0, CCW)", tags=("pulse",)),
        Manoeuvre("m_single_motor", "motor", MOTOR_DT, [(0.05, H), (0.1, (1.1, 1.0, 1.0, 1.0)), (0.35, H)],
                  "M1 (front-right) +10% for 100 ms (couples roll, pitch, yaw, z)", tags=("pulse",)),
        Manoeuvre("m_aggressive", "motor", MOTOR_DT, [], f"random per-motor thrust +/-12% every 25 ms (seed {seed})",
                  rows=np.concatenate(agg), tags=("random",)),
        Manoeuvre("m_ground", "motor", MOTOR_DT, [(d, (k,) * 4) for d, k in GND_PROFILE],
                  "vertical descent into ground effect (all motors equal, same thrust profile as sp_ground)",
                  init_z=Z_GND, tags=("ground",)),
    ]
    return ms


def all_manoeuvres() -> dict[str, Manoeuvre]:
    return {m.name: m for m in setpoint_manoeuvres() + motor_manoeuvres()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="write command files for all manoeuvres")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out" / "commands_nominal"))
    ap.add_argument("--mass", type=float, default=0.0306)
    ap.add_argument("--g", type=float, default=9.81)
    a = ap.parse_args()
    for m in all_manoeuvres().values():
        c = m.write(Path(a.out) / f"{m.name}.npz", a.mass, a.g)
        print(f"{m.name:<18} {m.level:<8} {m.duration:5.2f} s  {len(c):4d} rows  {m.desc}")
