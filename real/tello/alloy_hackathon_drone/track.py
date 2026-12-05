"""Publish one TelloTrack for each state packet into api.latest."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

from contracts.frames import RoomConfig
from tello_lib.flyer import STICK_PERIOD_S, TelloFlyer

import api
from api import TelloTrack
from config import RoomSetup
from log import FlightLog
from trajectory import MIN_PATH_HEIGHT_M, Sample, sample_at

# Tello SDK state stream: h and tof are centimetres.
_CM_TO_M = 0.01
# Room marks are measured to 1 cm (setup 6.7).
_HEIGHT_GRAIN_M = 0.01


@dataclass
class PlanState:
    samples: list[Sample] | None = None
    phase: str = "idle"
    play_t0: float | None = None
    frozen_elapsed_s: float | None = None
    lead_fraction: float = 0.0
    yaw_ref_deg: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set(self, **fields: object) -> None:
        with self._lock:
            for key, value in fields.items():
                setattr(self, key, value)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "samples": self.samples,
                "phase": self.phase,
                "play_t0": self.play_t0,
                "frozen_elapsed_s": self.frozen_elapsed_s,
                "lead_fraction": self.lead_fraction,
                "yaw_ref_deg": self.yaw_ref_deg,
            }


class Publisher:
    def __init__(self, flyer: TelloFlyer, setup: RoomSetup, log: FlightLog, plan: PlanState) -> None:
        self.flyer = flyer
        self.setup = setup
        self.log = log
        self.plan = plan
        self.land = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="tello-track", daemon=True)
        self._last_arrival: float | None = None
        self._dead: tuple[float, float, float] | None = None
        self._dead_time: float | None = None
        self._half_m = float(RoomConfig().half_width_m)
        api.latest.stale_s = setup.stale_link_s

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            arrived, raw, fields = self.flyer.latest_state()
            flying = bool(self.flyer.state().flying)
            if arrived is not None and flying and self.setup.stale_link_s is not None:
                if time.monotonic() - arrived > self.setup.stale_link_s:
                    self.land.set()
            if arrived is None or arrived == self._last_arrival:
                self._stop.wait(STICK_PERIOD_S)
                continue
            self._last_arrival = arrived
            self.log.state(arrived, raw, fields)
            message, reasons = self._message(arrived, fields, flying)
            api.latest.publish(message)
            self.log.track(message, reasons)
            if flying and self.setup.low_battery_pct is not None and message.battery_pct is not None:
                if message.battery_pct < self.setup.low_battery_pct:
                    self.land.set()

    def _message(self, arrived: float, fields: dict, flying: bool) -> tuple[TelloTrack, list[str]]:
        reasons: list[str] = []
        if not fields:
            reasons.append("state packet had no fields.")
        height = _cm_field(fields, "h")
        tof = _cm_field(fields, "tof")
        battery = _optional_float(fields.get("bat"))
        yaw_deg = _optional_float(fields.get("yaw"))
        plan = self.plan.snapshot()
        yaw = 0.0
        room_yaw = None
        if yaw_deg is not None and self.setup.axis is not None and plan["yaw_ref_deg"] is not None:
            room_yaw = self.setup.axis.room_yaw(yaw_deg, plan["yaw_ref_deg"])
            yaw = room_yaw
        elif flying:
            reasons.append("yaw is not in the room frame yet.")
        pos, vel = self._plan_motion(arrived, plan, height)
        error = self._plan_error(arrived, fields, pos, room_yaw)
        if self.setup.axis is None:
            reasons.append("axis map is OPEN.")
        if self.setup.takeoff_mark_m is None and plan["samples"] is None:
            reasons.append("takeoff mark is OPEN.")
        if flying and (height is None or height < MIN_PATH_HEIGHT_M - _HEIGHT_GRAIN_M):
            reasons.append("height is below 1.3 m.")
        if self.setup.low_battery_pct is not None and battery is not None and battery < self.setup.low_battery_pct:
            reasons.append("battery is below the limit.")
        if error is not None and self.setup.plan_error_limit_m is not None:
            size = math.sqrt(sum(part * part for part in error))
            if size > self.setup.plan_error_limit_m:
                reasons.append("plan_error is above the limit.")
        if abs(pos[0]) > self._half_m or abs(pos[1]) > self._half_m:
            reasons.append("reported position is outside the room fence.")
        message = TelloTrack(
            t=arrived,
            pos=pos,
            vel=vel,
            yaw=yaw,
            height_tof=tof if tof is not None else height,
            source="plan",
            plan_error=error,
            battery_pct=battery,
            flying=flying,
            link_age_s=max(0.0, time.monotonic() - arrived),
            ok=not reasons,
        )
        return message, reasons

    def _plan_motion(
        self,
        arrived: float,
        plan: dict,
        height: float | None,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        samples: list[Sample] | None = plan["samples"]
        mark = self.setup.takeoff_mark_m
        z = height if height is not None else (mark[2] if mark is not None else 0.0)
        if samples is None:
            if mark is None:
                return (0.0, 0.0, z), (0.0, 0.0, 0.0)
            return (mark[0], mark[1], z), (0.0, 0.0, 0.0)
        if plan["phase"] == "lead":
            start = samples[0]
            fraction = float(plan["lead_fraction"])
            velocity = tuple(fraction * part for part in start.vel)
            return start.pos, velocity  # type: ignore[return-value]
        if plan["play_t0"] is None or plan["phase"] in {"idle", "climb", "silence"}:
            return samples[0].pos, (0.0, 0.0, 0.0)
        elapsed = arrived - float(plan["play_t0"])
        if plan["frozen_elapsed_s"] is not None:
            elapsed = float(plan["frozen_elapsed_s"])
        sample = sample_at(samples, samples[0].t + elapsed - self.setup.applied_lag_s)
        return sample.pos, sample.vel

    def _plan_error(
        self,
        arrived: float,
        fields: dict,
        plan_pos: tuple[float, float, float],
        room_yaw: float | None,
    ) -> tuple[float, float, float] | None:
        scales = self.setup.speed_scales
        axis = self.setup.axis
        if scales is None or axis is None or room_yaw is None:
            return None
        raw = [_optional_float(fields.get(name)) for name in ("vgx", "vgy", "vgz")]
        if any(value is None for value in raw):
            return None
        tello = tuple(float(raw[index]) / scales[index] for index in range(3))
        room_vel = axis.velocity_to_room(tello, room_yaw)  # type: ignore[arg-type]
        if self._dead is None or self._dead_time is None:
            self._dead = plan_pos
            self._dead_time = arrived
            return (0.0, 0.0, 0.0)
        dt = arrived - self._dead_time
        self._dead_time = arrived
        if dt > 0 and (self.setup.stale_link_s is None or dt <= self.setup.stale_link_s):
            self._dead = tuple(self._dead[index] + room_vel[index] * dt for index in range(3))  # type: ignore[assignment]
        return tuple(self._dead[index] - plan_pos[index] for index in range(3))  # type: ignore[return-value]


def _cm_field(fields: dict, name: str) -> float | None:
    number = _optional_float(fields.get(name))
    if number is None:
        return None
    return number * _CM_TO_M


def _optional_float(value: object) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
