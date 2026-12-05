"""Load a simulator trajectory, convert it with contracts.frames, and run check 10.6."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from contracts.frames import RoomConfig, game_to_room, game_velocity_to_room, room_to_game, room_velocity_to_game
from contracts.log_schema import TRAJECTORY_COLUMNS

from config import RoomSetup

# P2 in plan-tasks: the Tello path stays at or above this room height.
MIN_PATH_HEIGHT_M = 1.3
# Tello SDK go speed, handoff 10.10.
GO_SPEED_MIN_CM_S = 10
GO_SPEED_MAX_CM_S = 100
# C6 straight path.
STRAIGHT_LENGTH_M = 2.0
STRAIGHT_SPEED_M_S = 0.36
# plan-sim samples the view at 10 Hz. The straight path uses that spacing.
STRAIGHT_SAMPLE_HZ = 10.0

Vec = tuple[float, float, float]
_DIRECTIONS: dict[str, Vec] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
}


@dataclass(frozen=True)
class Sample:
    t: float
    pos: Vec
    vel: Vec

    @property
    def speed_m_s(self) -> float:
        return math.sqrt(self.vel[0] ** 2 + self.vel[1] ** 2 + self.vel[2] ** 2)


@dataclass(frozen=True)
class LoadedPath:
    source: Path
    header: object
    samples: list[Sample]
    file_failures: list[str]


def load_trajectory(path: Path, setup: RoomSetup, method: str) -> LoadedPath:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    failures: list[str] = []
    header = raw.get("header") if isinstance(raw, dict) else None
    frame = raw.get("frame") if isinstance(raw, dict) else None
    rows = raw.get("trajectory") if isinstance(raw, dict) else None
    if frame != "game":
        failures.append(f"frame is {frame!r}. The file must say \"game\" (handoff 10.2).")
    if not isinstance(rows, list) or not rows:
        failures.append("trajectory is empty.")
        return LoadedPath(Path(path), header, [], failures)
    samples: list[Sample] = []
    for index, row in enumerate(rows):
        try:
            samples.append(_sample(row))
        except (KeyError, TypeError, ValueError) as ex:
            failures.append(f"row {index} cannot be read: {ex}")
    samples.sort(key=lambda sample: sample.t)
    times = [sample.t for sample in samples]
    if len(times) != len(set(times)):
        failures.append("two rows share the same t.")
    failures.extend(file_failures(samples, setup, method))
    return LoadedPath(Path(path), header, samples, failures)


def file_failures(samples: list[Sample], setup: RoomSetup, method: str) -> list[str]:
    """Defects in the converted path. Do not edit the file to hide them."""
    if len(samples) < 2:
        return ["the path needs at least two points."]
    failures: list[str] = []
    room = RoomConfig()
    half = float(room.half_width_m)
    ceiling = _ceiling_limit(setup)
    for index, sample in enumerate(samples):
        x, y, z = sample.pos
        if abs(x) > half or abs(y) > half:
            failures.append(
                f"point {index} at x={x:.3f} y={y:.3f} is outside the room fence ±{half:.3f} m (RoomConfig)."
            )
        if z < MIN_PATH_HEIGHT_M:
            failures.append(f"point {index} height {z:.3f} m is below {MIN_PATH_HEIGHT_M:.1f} m (P2).")
        if ceiling is not None and z >= ceiling:
            failures.append(
                f"point {index} height {z:.3f} m is not below the ceiling limit {ceiling:.3f} m "
                f"(ceiling {setup.ceiling_m} m minus clearance {setup.ceiling_clearance_m} m)."
            )
        speed_cm_s = cm_s(sample.speed_m_s)
        if method.upper() == "A" and not GO_SPEED_MIN_CM_S <= speed_cm_s <= GO_SPEED_MAX_CM_S:
            failures.append(
                f"point {index} speed {speed_cm_s} cm/s is outside the SDK go range "
                f"{GO_SPEED_MIN_CM_S}–{GO_SPEED_MAX_CM_S} cm/s (handoff 10.10)."
            )
        if method.upper() == "B" and setup.axis is not None and setup.rc_m_per_s_per_stick:
            sticks = setup.axis.sticks(sample.vel, 0.0, setup.rc_m_per_s_per_stick)
            if any(abs(round_half_up(stick)) > 100 for stick in sticks):
                failures.append(
                    f"point {index} speed needs rc outside -100..100, which is the SDK rc range."
                )
    if method.upper() == "A" and setup.axis is not None and not failures:
        from segments import build_segments

        try:
            build_segments(samples, setup.axis)
        except ValueError as ex:
            failures.append(str(ex))
    return failures


def write_straight(setup: RoomSetup, output: Path) -> tuple[Path, str]:
    """Write the C6 2 m line in the game frame, starting at the takeoff mark."""
    if setup.takeoff_mark_m is None:
        raise RuntimeError("takeoff_mark_m is OPEN, so the 2 m line has no start point.")
    chosen: tuple[str, list[Sample]] | None = None
    reasons: list[str] = []
    for name, direction in _DIRECTIONS.items():
        samples = _straight_samples(setup.takeoff_mark_m, direction)
        failures = file_failures(samples, setup, "A")
        if not failures:
            chosen = (name, samples)
            break
        reasons.append(f"{name}: {failures[0]}")
    if chosen is None:
        raise RuntimeError("the 2 m line does not fit from this mark. " + " ".join(reasons))
    direction_name, samples = chosen
    payload = {
        "header": {
            "source": "real/tello check C6",
            "length_m": STRAIGHT_LENGTH_M,
            "speed_m_s": STRAIGHT_SPEED_M_S,
            "height_m": MIN_PATH_HEIGHT_M,
            "direction": direction_name,
        },
        "frame": "game",
        "trajectory": [_game_row(sample) for sample in samples],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output, direction_name


def sample_at(samples: list[Sample], t: float) -> Sample:
    if t <= samples[0].t:
        return samples[0]
    if t >= samples[-1].t:
        return samples[-1]
    for index in range(1, len(samples)):
        nxt = samples[index]
        if nxt.t < t:
            continue
        prev = samples[index - 1]
        span = nxt.t - prev.t
        mix = 0.0 if span <= 0 else (t - prev.t) / span
        return Sample(t, _lerp(prev.pos, nxt.pos, mix), _lerp(prev.vel, nxt.vel, mix))
    return samples[-1]


def cm_s(speed_m_s: float) -> int:
    return round_half_up(speed_m_s * 100.0)


def round_half_up(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))
    return -int(math.floor(-value + 0.5))


def _straight_samples(mark: Vec, direction: Vec) -> list[Sample]:
    duration = STRAIGHT_LENGTH_M / STRAIGHT_SPEED_M_S
    steps = max(1, int(math.floor(duration * STRAIGHT_SAMPLE_HZ + 0.5)))
    samples: list[Sample] = []
    for index in range(steps + 1):
        mix = index / steps
        samples.append(
            Sample(
                t=duration * mix,
                pos=(
                    mark[0] + direction[0] * STRAIGHT_LENGTH_M * mix,
                    mark[1] + direction[1] * STRAIGHT_LENGTH_M * mix,
                    MIN_PATH_HEIGHT_M,
                ),
                vel=(
                    direction[0] * STRAIGHT_SPEED_M_S,
                    direction[1] * STRAIGHT_SPEED_M_S,
                    0.0,
                ),
            )
        )
    return samples


def _game_row(sample: Sample) -> dict[str, float]:
    position = tuple(float(room_to_game(part)) for part in sample.pos)
    velocity = tuple(float(room_velocity_to_game(part)) for part in sample.vel)
    values = (sample.t, *position, *velocity)
    return {key: float(value) for key, value in zip(TRAJECTORY_COLUMNS, values, strict=True)}


def _sample(row: object) -> Sample:
    fields = _row_dict(row)
    position = (
        float(game_to_room(float(fields["x"]))),
        float(game_to_room(float(fields["y"]))),
        float(game_to_room(float(fields["z"]))),
    )
    velocity = (
        float(game_velocity_to_room(float(fields["vx"]))),
        float(game_velocity_to_room(float(fields["vy"]))),
        float(game_velocity_to_room(float(fields["vz"]))),
    )
    if not all(math.isfinite(part) for part in (float(fields["t"]), *position, *velocity)):
        raise ValueError("a value is not finite")
    return Sample(float(fields["t"]), position, velocity)


def _row_dict(row: object) -> dict:
    if isinstance(row, dict):
        missing = [key for key in TRAJECTORY_COLUMNS if key not in row]
        if missing:
            raise KeyError(", ".join(missing))
        return row
    if isinstance(row, (list, tuple)) and len(row) == len(TRAJECTORY_COLUMNS):
        return dict(zip(TRAJECTORY_COLUMNS, row, strict=True))
    raise TypeError("a row must be an object or seven values t,x,y,z,vx,vy,vz")


def _ceiling_limit(setup: RoomSetup) -> float | None:
    if setup.ceiling_m is None or setup.ceiling_clearance_m is None or not setup.clearance_reason:
        return None
    return setup.ceiling_m - setup.ceiling_clearance_m


def _lerp(start: Vec, end: Vec, mix: float) -> Vec:
    return tuple(start[index] + (end[index] - start[index]) * mix for index in range(3))  # type: ignore[return-value]
