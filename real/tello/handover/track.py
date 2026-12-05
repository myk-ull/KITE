"""Reconstruct section 9 TelloTrack rows for postflight review."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import cos, hypot, isfinite, remainder, sin, tau
from typing import Literal

from contracts.log_schema import TRAJECTORY_COLUMNS

Vector = tuple[float, float, float]


@dataclass(frozen=True)
class TelemetryCalibration:
    """Measured field conversions for a single recording.

    A calibration JSON object can be unpacked into ``TelemetryCalibration(**data)``.
    It has these keys:

    - ``velocity_fields``: array ordering ``vgx``, ``vgy`` and ``vgz`` by
      calibrated forward, left and up.
    - ``velocity_m_s_per_unit``: array of three signed scales for those fields.
    - ``velocity_frame``: ``"body"`` (rotate by packet heading) or ``"takeoff"``
      (rotate by the fixed heading of the takeoff mark).
    - ``yaw_rad_per_unit`` and ``yaw_offset_rad``: signed scale and room-frame
      offset applied to raw ``yaw``. Room yaw increases toward room +y.
    - ``takeoff_heading_rad``: room heading of the takeoff mark.
    - ``tof_m_per_unit``: positive scale from raw ``tof`` to metres.
    """

    velocity_fields: tuple[str, str, str]
    velocity_m_s_per_unit: Vector
    velocity_frame: Literal["body", "takeoff"]
    yaw_rad_per_unit: float
    yaw_offset_rad: float
    takeoff_heading_rad: float
    tof_m_per_unit: float


@dataclass(frozen=True)
class TelloTrack:
    t: float
    pos: Vector | None
    vel: Vector | None
    yaw: float | None
    height_tof: float | None
    source: Literal["plan"]
    plan_error: Vector | None
    battery_pct: float | None
    flying: bool | None
    link_age_s: float
    ok: bool
    packet_gap_s: float | None


def _number(value: object) -> float | None:
    if type(value) not in (int, float, str):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if isfinite(number) else None


def _required_number(value: object, label: str) -> float:
    number = _number(value)
    if number is None:
        raise ValueError(f"{label} must be finite and numeric")
    return number


def _room_velocity(
    fields: Mapping[str, object], calibration: TelemetryCalibration, heading: float | None,
) -> Vector | None:
    forward, left, up = (_number(fields.get(field)) for field in calibration.velocity_fields)
    if heading is None or forward is None or left is None or up is None:
        return None
    forward_scale, left_scale, up_scale = calibration.velocity_m_s_per_unit
    forward *= forward_scale
    left *= left_scale
    up *= up_scale
    c, s = cos(heading), sin(heading)
    velocity = (c * forward - s * left, s * forward + c * left, up)
    return velocity if all(map(isfinite, velocity)) else None


def reconstruct_track(
    packet_rows: Sequence[Mapping[str, object]],
    room_plan: Sequence[Mapping[str, object]],
    *,
    plan_start_t: float,
    lag_s: float,
    initial_pos_m: Vector,
    calibration: TelemetryCalibration,
    max_packet_gap_s: float,
    max_plan_error_m: float,
) -> list[TelloTrack]:
    """Use ``reconstruct_track`` on a completed recording, one row per packet.

    Load the recorder JSONL into a sequence of objects with ``t`` and ``fields``.
    An optional row-level boolean ``flying`` can be joined from recorded flight
    state. Raw packets alone leave it unknown. Both clocks must be from the same
    laptop monotonic timeline. ``initial_pos_m`` is the independently known room
    position at the first packet, for example the surveyed mark for a grounded
    first packet. Use one recording segment per known position anchor.

    Supply the commanded trajectory as room-frame rows with the shared
    ``t, x, y, z, vx, vy, vz`` columns. Convert game exports with contracts.frames
    before calling. ``plan_start_t`` is the commanded start time on the packet
    clock and corresponds to the first plan row. Positive C8 lag delays the plan.
    Position and velocity are interpolated separately inside the shifted plan.
    They are unavailable before it starts and after it ends.

    ``link_age_s`` is zero at each packet's arrival. ``packet_gap_s`` records the
    elapsed time since the preceding packet, if any. Velocity is trapezoidally
    integrated in the room frame. A missing usable velocity or a gap beyond the
    supplied limit breaks the integral and leaves subsequent position errors
    unknown. ``ok`` requires plan coverage, calibrated telemetry (velocity, yaw,
    ToF and battery), and a Euclidean plan error within the supplied limit.
    Flight status is reported independently. Document where both limits came from.
    """
    if len(room_plan) < 2:
        raise ValueError("room_plan needs at least two timed rows")
    if not all(map(isfinite, (plan_start_t, lag_s, max_packet_gap_s, max_plan_error_m))):
        raise ValueError("plan timing and validity limits must be finite")
    if lag_s < 0 or max_packet_gap_s <= 0 or max_plan_error_m < 0:
        raise ValueError("require nonnegative lag and plan error limit, and a positive gap limit")
    if len(initial_pos_m) != 3 or not all(map(isfinite, initial_pos_m)):
        raise ValueError("initial_pos_m must be a finite room position")
    if sorted(calibration.velocity_fields) != ["vgx", "vgy", "vgz"]:
        raise ValueError("velocity_fields must order vgx, vgy and vgz by calibrated axis")
    velocity_scales = calibration.velocity_m_s_per_unit
    if len(velocity_scales) != 3 or not all(isfinite(scale) and scale != 0 for scale in velocity_scales):
        raise ValueError("calibration needs three finite, nonzero velocity scales")
    if calibration.velocity_frame not in ("body", "takeoff"):
        raise ValueError("velocity_frame must be body or takeoff")
    angle_and_height_calibration = (
        calibration.yaw_rad_per_unit, calibration.yaw_offset_rad,
        calibration.takeoff_heading_rad, calibration.tof_m_per_unit,
    )
    if not all(map(isfinite, angle_and_height_calibration)):
        raise ValueError("yaw and ToF calibration must be finite")
    if calibration.yaw_rad_per_unit == 0 or calibration.tof_m_per_unit <= 0:
        raise ValueError("yaw scale must be nonzero and ToF scale must be positive")

    plan = [
        tuple(_required_number(row.get(key), f"room_plan[{index}].{key}") for key in TRAJECTORY_COLUMNS)
        for index, row in enumerate(room_plan)
    ]
    shifted_start = plan_start_t + lag_s
    plan_times = [shifted_start + (sample[0] - plan[0][0]) for sample in plan]
    if not all(map(isfinite, plan_times)) or any(a >= b for a, b in zip(plan_times, plan_times[1:])):
        raise ValueError("shifted plan times must be finite and strictly increasing")

    result = []
    previous_t = None
    previous_velocity = None
    deadreckoned = tuple(initial_pos_m)
    for index, row in enumerate(packet_rows):
        t = _required_number(row.get("t"), f"packet_rows[{index}].t")
        gap = None if previous_t is None else t - previous_t
        if gap is not None and (not isfinite(gap) or gap <= 0):
            raise ValueError(f"packet_rows[{index}].t must strictly increase")

        fields = row.get("fields")
        if not isinstance(fields, Mapping):
            fields = {}
        raw_yaw = _number(fields.get("yaw"))
        yaw = None
        if raw_yaw is not None:
            angle = raw_yaw * calibration.yaw_rad_per_unit + calibration.yaw_offset_rad
            if isfinite(angle):
                yaw = remainder(angle, tau)
        heading = yaw if calibration.velocity_frame == "body" else calibration.takeoff_heading_rad
        measured_velocity = _room_velocity(fields, calibration, heading)
        raw_tof = _number(fields.get("tof"))
        height_tof = None if raw_tof is None else _number(raw_tof * calibration.tof_m_per_unit)
        if height_tof is not None and height_tof < 0:
            height_tof = None
        battery = _number(fields.get("bat"))
        if battery is not None and not 0 <= battery <= 100:
            battery = None
        flying = row.get("flying")

        if measured_velocity is None or (gap is not None and gap > max_packet_gap_s):
            deadreckoned = None
        if deadreckoned is not None and gap is not None:
            # An intact integral implies a usable velocity at both endpoints.
            deadreckoned = tuple(
                p + (v_before * 0.5 + v_now * 0.5) * gap
                for p, v_before, v_now in zip(deadreckoned, previous_velocity, measured_velocity)
            )
            if not all(map(isfinite, deadreckoned)):
                deadreckoned = None

        pos = vel = error = None
        if plan_times[0] <= t <= plan_times[-1]:
            upper = bisect_right(plan_times, t)
            if t == plan_times[upper - 1]:
                sample = plan[upper - 1][1:]
            else:
                weight = (t - plan_times[upper - 1]) / (plan_times[upper] - plan_times[upper - 1])
                sample = tuple(
                    a * (1 - weight) + b * weight
                    for a, b in zip(plan[upper - 1][1:], plan[upper][1:])
                )
            pos, vel = sample[:3], sample[3:]
            if deadreckoned is not None:
                difference = tuple(measured - planned for measured, planned in zip(deadreckoned, pos))
                if all(map(isfinite, difference)):
                    error = difference

        result.append(TelloTrack(
            t=t, pos=pos, vel=vel, yaw=yaw, height_tof=height_tof, source="plan",
            plan_error=error, battery_pct=battery, flying=flying if type(flying) is bool else None,
            link_age_s=0.0, packet_gap_s=gap,
            ok=(yaw is not None and height_tof is not None and battery is not None
                and error is not None and hypot(*error) <= max_plan_error_m),
        ))
        previous_t = t
        previous_velocity = measured_velocity
    return result
