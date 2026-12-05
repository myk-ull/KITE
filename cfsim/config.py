"""Switchable extras and room geometry.

Every non-ideal effect is individually switchable so comparisons against reference sims can disable it:

| extra          | effect when on                                                                          |
|----------------|-----------------------------------------------------------------------------------------|
| sensor_noise   | gyro white noise + per-drone gyro bias (before the firmware 80 Hz LPF)                  |
| estimator      | Flow-deck/Kalman error model (drift, noise, 100 Hz sample-and-hold) instead of truth    |
| radio          | uplink/downlink latency, jitter and loss (else packets arrive instantly)                 |
| battery        | LiPo drain + internal-resistance sag (else constant terminal voltage bat_v_fixed)       |
| drafts         | slowly varying indoor air velocity (OU) acting through the drag model                  |
| ground_effect  | per-rotor Li-form thrust gain near the floor                                           |
| drag           | linear body drag (physics; kept on in "none" — use override drag_lin=0 to remove)      |
| rotor_inertia  | rotor gyroscopic + spin-up reaction torques (physics; on in "none", prop_inertia=0 off) |
| pwm_quant      | firmware 8-bit motor PWM quantisation (duty = (pwm >> 8)/256, timer period 256)          |
| tumble_check   | firmware supervisor tumble detection -> motors locked                                    |
| downwash       | prop-wash force from drones above in the same world (multi-drone worlds)                 |
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EXTRAS = ("sensor_noise", "estimator", "radio", "battery", "drafts", "ground_effect", "drag", "rotor_inertia",
          "pwm_quant", "tumble_check", "downwash")
EXTRAS_DEFAULT = {k: True for k in EXTRAS} | {"downwash": False}
EXTRAS_NONE = {k: False for k in EXTRAS} | {"drag": True, "rotor_inertia": True}

# kernel flag indices (int64 array)
F_SENSOR_NOISE, F_ESTIMATOR, F_RADIO, F_BATTERY, F_DRAFTS, F_GROUND_EFFECT, F_DRAG, F_ROTOR_INERTIA, \
    F_PWM_QUANT, F_TUMBLE, F_DOWNWASH = range(11)
F_FLOOR, F_WALLS, F_CRASH = 11, 12, 13
NFLAGS = 14


def resolve_extras(extras) -> dict:
    """'default' | 'none' | dict (missing keys default to the 'default' set, or to 'none' if the dict has
    "base": "none")."""
    if extras is None or extras == "default":
        return dict(EXTRAS_DEFAULT)
    if extras == "none":
        return dict(EXTRAS_NONE)
    if isinstance(extras, dict):
        d = dict(extras)
        base = d.pop("base", "default")
        out = dict(EXTRAS_NONE if base == "none" else EXTRAS_DEFAULT)
        bad = set(d) - set(EXTRAS)
        if bad:
            raise ValueError(f"unknown extras {sorted(bad)}; valid: {EXTRAS}")
        out.update({k: bool(v) for k, v in d.items()})
        return out
    raise ValueError(f"extras must be 'default', 'none' or a dict, got {extras!r}")


@dataclass
class Room:
    """Sealed room, origin at the centre of the floor, z up. Walls at x = +-size_x/2, y = +-size_y/2."""
    size_x: float = 6.0
    size_y: float = 6.0
    height: float = 3.0
    floor: bool = True            # floor contact (landed state)
    walls: bool = True            # walls + ceiling exist
    crash: bool = True            # contacts that are too hard / any wall or ceiling touch end the episode
    body_radius: float = 0.07     # m, rotor-tip radius for wall contact (0.0325*sqrt2 + 0.0235)
    top_clearance: float = 0.03   # m, CoM to top of the drone for ceiling contact
    crash_vz: float = 2.0         # m/s, vertical floor-impact speed that counts as a crash (ASSUMPTION)
    crash_vxy: float = 1.0        # m/s, horizontal speed at floor contact that counts as a crash (ASSUMPTION)
    crash_tilt_deg: float = 45.0  # tilt at floor contact that counts as a crash (ASSUMPTION)

    def as_array(self) -> np.ndarray:
        return np.array([-self.size_x / 2, self.size_x / 2, -self.size_y / 2, self.size_y / 2, self.height,
                         self.body_radius, self.top_clearance, self.crash_vz, self.crash_vxy,
                         np.cos(np.radians(self.crash_tilt_deg))], dtype=np.float64)


R_XMIN, R_XMAX, R_YMIN, R_YMAX, R_HEIGHT, R_BODY_R, R_TOP, R_CRASH_VZ, R_CRASH_VXY, R_CRASH_COS = range(10)


def flags_array(extras: dict, room: Room) -> np.ndarray:
    f = np.zeros(NFLAGS, np.int64)
    for i, k in enumerate(EXTRAS):
        f[i] = int(bool(extras[k]))
    f[F_FLOOR] = int(room.floor)
    f[F_WALLS] = int(room.walls)
    f[F_CRASH] = int(room.crash)
    return f
