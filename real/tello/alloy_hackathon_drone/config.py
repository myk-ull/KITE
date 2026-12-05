"""Room measurements. Unknown values stay null and block a path flight.

Numbers written here come from the room, from checks C1–C5, or from the Tello SDK.
This file does not invent them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = ROOT / "room.json"

Vec = tuple[float, float, float]

_VECTORS: dict[str, Vec] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


@dataclass(frozen=True)
class AxisMap:
    """Measured map from Tello command axes to the room frame.

    ``go_frame`` is ``body`` when a later ``go +x`` follows the nose, and
    ``takeoff`` when it stays on the takeoff arrow. Check C4 records which.
    """

    go_x: Vec
    go_y: Vec
    go_z: Vec
    rc_forward: Vec
    rc_right: Vec
    rc_up: Vec
    yaw_sign: int
    go_frame: str
    cw: str
    labels: dict[str, str]

    def room_yaw(self, yaw_deg: float, yaw_ref_deg: float) -> float:
        return self.yaw_sign * math.radians(float(yaw_deg) - float(yaw_ref_deg))

    def go_cm(self, delta_m: Vec, yaw_rad: float) -> tuple[int, int, int]:
        yaw = 0.0 if self.go_frame == "takeoff" else float(yaw_rad)
        axes = (_rot_z(self.go_x, yaw), _rot_z(self.go_y, yaw), _rot_z(self.go_z, yaw))
        return tuple(_to_cm(_dot(delta_m, axis)) for axis in axes)  # type: ignore[return-value]

    def velocity_to_room(self, tello_m_s: Vec, yaw_rad: float) -> Vec:
        yaw = 0.0 if self.go_frame == "takeoff" else float(yaw_rad)
        axes = (_rot_z(self.go_x, yaw), _rot_z(self.go_y, yaw), _rot_z(self.go_z, yaw))
        return (
            tello_m_s[0] * axes[0][0] + tello_m_s[1] * axes[1][0] + tello_m_s[2] * axes[2][0],
            tello_m_s[0] * axes[0][1] + tello_m_s[1] * axes[1][1] + tello_m_s[2] * axes[2][1],
            tello_m_s[0] * axes[0][2] + tello_m_s[1] * axes[1][2] + tello_m_s[2] * axes[2][2],
        )

    def sticks(self, vel_m_s: Vec, yaw_rad: float, gain_m_s_per_stick: float) -> tuple[float, float, float]:
        """Return (left/right, forward, up) stick units for a room velocity."""
        yaw = float(yaw_rad)
        right = _rot_z(self.rc_right, yaw)
        forward = _rot_z(self.rc_forward, yaw)
        up = self.rc_up
        gain = float(gain_m_s_per_stick)
        return (
            _dot(vel_m_s, right) / gain,
            _dot(vel_m_s, forward) / gain,
            _dot(vel_m_s, up) / gain,
        )


@dataclass(frozen=True)
class RoomSetup:
    path: Path
    takeoff_mark_m: Vec | None
    crazyflie_mark_m: Vec | None
    ceiling_m: float | None
    ceiling_clearance_m: float | None
    clearance_reason: str
    low_battery_pct: float | None
    low_battery_reason: str
    command_lag_s: float | None
    stale_link_s: float | None
    lead_in_s: float | None
    plan_error_limit_m: float | None
    rc_m_per_s_per_stick: float | None
    vgx_units_per_m: float | None
    vgy_units_per_m: float | None
    vgz_units_per_m: float | None
    axis: AxisMap | None

    @property
    def applied_lag_s(self) -> float:
        """Shift used for the plan source. Unmeasured lag shifts by 0."""
        if self.command_lag_s is None:
            return 0.0
        return float(self.command_lag_s)

    @property
    def speed_scales(self) -> tuple[float, float, float] | None:
        if self.vgx_units_per_m is None or self.vgy_units_per_m is None or self.vgz_units_per_m is None:
            return None
        return (self.vgx_units_per_m, self.vgy_units_per_m, self.vgz_units_per_m)

    def public(self) -> dict:
        axis = None if self.axis is None else dict(self.axis.labels)
        return {
            "takeoff_mark_m": self.takeoff_mark_m,
            "crazyflie_mark_m": self.crazyflie_mark_m,
            "ceiling_m": self.ceiling_m,
            "ceiling_clearance_m": self.ceiling_clearance_m,
            "clearance_reason": self.clearance_reason,
            "low_battery_pct": self.low_battery_pct,
            "low_battery_reason": self.low_battery_reason,
            "command_lag_s": self.command_lag_s,
            "stale_link_s": self.stale_link_s,
            "lead_in_s": self.lead_in_s,
            "plan_error_limit_m": self.plan_error_limit_m,
            "rc_m_per_s_per_stick": self.rc_m_per_s_per_stick,
            "vgx_units_per_m": self.vgx_units_per_m,
            "vgy_units_per_m": self.vgy_units_per_m,
            "vgz_units_per_m": self.vgz_units_per_m,
            "axis": axis,
            "applied_lag_s": self.applied_lag_s,
            "lag_measured": self.command_lag_s is not None,
        }


def load_config(path: Path | None = None) -> RoomSetup:
    file = Path(path) if path is not None else DEFAULT_PATH
    raw = json.loads(file.read_text(encoding="utf-8"))
    clearance = str(raw.get("clearance_reason") or "").strip()
    battery_reason = str(raw.get("low_battery_reason") or "").strip()
    return RoomSetup(
        path=file,
        takeoff_mark_m=_vec(raw.get("takeoff_mark_m"), "takeoff_mark_m"),
        crazyflie_mark_m=_vec(raw.get("crazyflie_mark_m"), "crazyflie_mark_m"),
        ceiling_m=_optional_float(raw.get("ceiling_m")),
        ceiling_clearance_m=_optional_float(raw.get("ceiling_clearance_m")),
        clearance_reason=clearance,
        low_battery_pct=_optional_float(raw.get("low_battery_pct")),
        low_battery_reason=battery_reason,
        command_lag_s=_optional_float(raw.get("command_lag_s")),
        stale_link_s=_optional_float(raw.get("stale_link_s")),
        lead_in_s=_optional_float(raw.get("lead_in_s")),
        plan_error_limit_m=_optional_float(raw.get("plan_error_limit_m")),
        rc_m_per_s_per_stick=_optional_float(raw.get("rc_m_per_s_per_stick")),
        vgx_units_per_m=_optional_float(raw.get("vgx_units_per_m")),
        vgy_units_per_m=_optional_float(raw.get("vgy_units_per_m")),
        vgz_units_per_m=_optional_float(raw.get("vgz_units_per_m")),
        axis=_axis(raw.get("axis")),
    )


def flight_blockers(setup: RoomSetup) -> list[str]:
    """OPEN items that stop a path flight. These are not defects in the trajectory file."""
    missing: list[str] = []
    if setup.takeoff_mark_m is None:
        missing.append("takeoff_mark_m is OPEN (room setup 6.7, metres from the room origin).")
    if setup.ceiling_m is None or setup.ceiling_clearance_m is None or not setup.clearance_reason:
        missing.append("ceiling_m, ceiling_clearance_m, and clearance_reason are OPEN (room setup 6.8 and check 10.6c).")
    if setup.low_battery_pct is None or not setup.low_battery_reason:
        missing.append("low_battery_pct and low_battery_reason are OPEN (set them from check C2).")
    if setup.stale_link_s is None or setup.stale_link_s <= 0:
        missing.append("stale_link_s is OPEN (set it from the state rate in check C1, in seconds).")
    if setup.lead_in_s is None or setup.lead_in_s <= 0:
        missing.append("lead_in_s is OPEN (set it after you see how long the Tello takes to reach the path speed).")
    if setup.rc_m_per_s_per_stick is None or setup.rc_m_per_s_per_stick <= 0:
        missing.append("rc_m_per_s_per_stick is OPEN (set it from check C3, metres per second for one stick unit).")
    if setup.axis is None:
        missing.append("axis is OPEN (set it from check C4).")
    return missing


def path_blockers(setup: RoomSetup) -> list[str]:
    """Flight blockers plus measurements that do not by themselves stop a flight."""
    notes = flight_blockers(setup)
    if setup.command_lag_s is None:
        notes.append("command_lag_s is OPEN. The plan source uses a shift of 0 until check C5 or C8.")
    if setup.speed_scales is None:
        notes.append("vgx/vgy/vgz units are OPEN. plan_error stays empty until check C3 fills them.")
    if setup.plan_error_limit_m is None:
        notes.append("plan_error_limit_m is OPEN. ok is not cleared by plan_error until you set a limit.")
    if setup.crazyflie_mark_m is None:
        notes.append("crazyflie_mark_m is OPEN. Tell Ethan when you measure it (room setup 6.7).")
    return notes


def _vec(value: object, name: str) -> Vec | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} needs three metres [x, y, z], or null.")
    return (float(value[0]), float(value[1]), float(value[2]))


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _axis(value: object) -> AxisMap | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("axis must be an object or null.")
    labels = {key: str(value[key]) for key in ("go_x", "go_y", "go_z", "rc_forward", "rc_right", "rc_up", "go_frame", "cw")}
    vectors = {key: _VECTORS[labels[key]] for key in ("go_x", "go_y", "go_z", "rc_forward", "rc_right", "rc_up")}
    if not _permutation(vectors["go_x"], vectors["go_y"], vectors["go_z"]):
        raise ValueError("go_x, go_y, and go_z must point along three different room axes.")
    if not _permutation(vectors["rc_forward"], vectors["rc_right"], vectors["rc_up"]):
        raise ValueError("rc_forward, rc_right, and rc_up must point along three different room axes.")
    yaw_sign = int(value["yaw_sign"])
    if yaw_sign not in (1, -1):
        raise ValueError("yaw_sign must be 1 or -1.")
    frame = labels["go_frame"]
    if frame not in ("body", "takeoff"):
        raise ValueError("go_frame must be body or takeoff.")
    if labels["cw"] not in ("left", "right"):
        raise ValueError("cw must be left or right, as seen from above.")
    labels["yaw_sign"] = str(yaw_sign)
    return AxisMap(
        go_x=vectors["go_x"],
        go_y=vectors["go_y"],
        go_z=vectors["go_z"],
        rc_forward=vectors["rc_forward"],
        rc_right=vectors["rc_right"],
        rc_up=vectors["rc_up"],
        yaw_sign=yaw_sign,
        go_frame=frame,
        cw=labels["cw"],
        labels=labels,
    )


def _permutation(*vectors: Vec) -> bool:
    used: set[int] = set()
    for vector in vectors:
        hits = [index for index, part in enumerate(vector) if part != 0]
        if len(hits) != 1 or abs(vector[hits[0]]) != 1:
            return False
        used.add(hits[0])
    return len(used) == 3


def _rot_z(vector: Vec, yaw_rad: float) -> Vec:
    if yaw_rad == 0:
        return vector
    cos = math.cos(yaw_rad)
    sin = math.sin(yaw_rad)
    return (cos * vector[0] - sin * vector[1], sin * vector[0] + cos * vector[1], vector[2])


def _dot(left: Vec, right: Vec) -> float:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _to_cm(metres: float) -> int:
    scaled = float(metres) * 100.0
    if scaled >= 0:
        return int(math.floor(scaled + 0.5))
    return -int(math.floor(-scaled + 0.5))
