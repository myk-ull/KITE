"""Turn a room path into SDK go and curve commands.

A straight run becomes one go. A bend becomes a curve when the SDK arc rules
allow it. The 1 cm chord test is the SDK command resolution: go takes integer
centimetres. Limits of ±500 cm, the ±20 cm dead zone, and go speed 10–100 cm/s
are handoff 10.10. Curve speed 10–60 cm/s and arc radius 0.5–10 m are the
Tello SDK curve command.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from config import AxisMap
from trajectory import GO_SPEED_MIN_CM_S, Sample, cm_s

# SDK go coordinate box and dead zone, handoff 10.10.
GO_LIMIT_CM = 500
GO_DEAD_CM = 20
# SDK curve command, djitellopy curve_xyz_speed (Tello SDK).
CURVE_SPEED_MAX_CM_S = 60
CURVE_RADIUS_MIN_M = 0.5
CURVE_RADIUS_MAX_M = 10.0
# Integer centimetre commands. A point farther than this from the chord is a bend.
CHORD_TOL_M = 0.01

Vec = tuple[float, float, float]


@dataclass(frozen=True)
class Segment:
    kind: str
    start: int
    end: int
    mid: int | None
    speed_cm_s: int

    def command(self, samples: list[Sample], axis: AxisMap, yaw_rad: float) -> str:
        origin = samples[self.start].pos
        end = _sub(samples[self.end].pos, origin)
        x, y, z = axis.go_cm(end, yaw_rad)
        if self.kind == "go":
            if not legal_go(x, y, z):
                raise ValueError(f"go {x} {y} {z} is outside the SDK go limits.")
            return f"go {x} {y} {z} {self.speed_cm_s}"
        if self.mid is None:
            raise ValueError("a curve needs a middle point.")
        mid = _sub(samples[self.mid].pos, origin)
        x1, y1, z1 = axis.go_cm(mid, yaw_rad)
        if not legal_curve(x1, y1, z1, x, y, z, self.speed_cm_s):
            raise ValueError(f"curve {x1} {y1} {z1} {x} {y} {z} {self.speed_cm_s} is outside the SDK curve limits.")
        return f"curve {x1} {y1} {z1} {x} {y} {z} {self.speed_cm_s}"


def build_segments(samples: list[Sample], axis: AxisMap) -> list[Segment]:
    if len(samples) < 2:
        raise ValueError("the path needs at least two points.")
    segments: list[Segment] = []
    index = 0
    last = len(samples) - 1
    while index < last:
        speed = cm_s(samples[index].speed_m_s)
        farthest = _straight_end(samples, axis, index, speed)
        if farthest is None:
            if index + 2 <= last and _curve_ok(samples, axis, index, index + 1, index + 2, speed):
                segments.append(Segment("curve", index, index + 2, index + 1, speed))
                index += 2
                continue
            raise ValueError(
                "a step is inside the SDK ±20 cm dead zone, or outside ±500 cm, so go cannot fly it. "
                "The file was not changed."
            )
        if farthest == index + 1 and index + 2 <= last and _curve_ok(samples, axis, index, index + 1, index + 2, speed):
            segments.append(Segment("curve", index, index + 2, index + 1, speed))
            index += 2
            continue
        segments.append(Segment("go", index, farthest, None, speed))
        index = farthest
    return segments


def legal_go(x: int, y: int, z: int) -> bool:
    if any(value < -GO_LIMIT_CM or value > GO_LIMIT_CM for value in (x, y, z)):
        return False
    if all(-GO_DEAD_CM <= value <= GO_DEAD_CM for value in (x, y, z)):
        return False
    return True


def legal_curve(x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, speed: int) -> bool:
    coords = (x1, y1, z1, x2, y2, z2)
    if any(value < -GO_LIMIT_CM or value > GO_LIMIT_CM for value in coords):
        return False
    if not GO_SPEED_MIN_CM_S <= speed <= CURVE_SPEED_MAX_CM_S:
        return False
    pairs = ((x1, x2), (y1, y2), (z1, z2))
    for left, right in pairs:
        if left == 0 and right == 0:
            continue
        if -GO_DEAD_CM <= left <= GO_DEAD_CM and -GO_DEAD_CM <= right <= GO_DEAD_CM:
            return False
    return True


def _straight_end(samples: list[Sample], axis: AxisMap, start: int, speed: int) -> int | None:
    accepted: int | None = None
    origin = samples[start].pos
    for index in range(start + 1, len(samples)):
        if cm_s(samples[index].speed_m_s) != speed and index > start + 1:
            break
        end = samples[index].pos
        if any(_off_chord(origin, end, samples[mid].pos) for mid in range(start + 1, index)):
            break
        command = axis.go_cm(_sub(end, origin), 0.0)
        if any(abs(part) > GO_LIMIT_CM for part in command):
            break
        if not legal_go(*command):
            if accepted is None:
                continue
            break
        accepted = index
        if cm_s(samples[index].speed_m_s) != speed:
            break
    return accepted


def _curve_ok(samples: list[Sample], axis: AxisMap, start: int, mid: int, end: int, speed: int) -> bool:
    if speed > CURVE_SPEED_MAX_CM_S:
        return False
    radius = _circumradius(samples[start].pos, samples[mid].pos, samples[end].pos)
    if not CURVE_RADIUS_MIN_M <= radius <= CURVE_RADIUS_MAX_M:
        return False
    origin = samples[start].pos
    x1, y1, z1 = axis.go_cm(_sub(samples[mid].pos, origin), 0.0)
    x2, y2, z2 = axis.go_cm(_sub(samples[end].pos, origin), 0.0)
    return legal_curve(x1, y1, z1, x2, y2, z2, speed)


def _off_chord(start: Vec, end: Vec, point: Vec) -> bool:
    chord = _sub(end, start)
    offset = _sub(point, start)
    length_sq = _dot(chord, chord)
    if length_sq <= 1e-12:
        return _dist(point, start) > CHORD_TOL_M
    mix = min(1.0, max(0.0, _dot(offset, chord) / length_sq))
    nearest = tuple(start[index] + mix * chord[index] for index in range(3))
    return _dist(point, nearest) > CHORD_TOL_M


def _circumradius(a: Vec, b: Vec, c: Vec) -> float:
    ab = _dist(a, b)
    bc = _dist(b, c)
    ca = _dist(c, a)
    cross = _cross(_sub(b, a), _sub(c, a))
    area_twice = math.sqrt(_dot(cross, cross))
    if area_twice < 1e-9:
        return math.inf
    return (ab * bc * ca) / (2.0 * area_twice)


def _sub(left: Vec, right: Vec) -> Vec:
    return (left[0] - right[0], left[1] - right[1], left[2] - right[2])


def _dot(left: Vec, right: Vec) -> float:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _cross(left: Vec, right: Vec) -> Vec:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _dist(left: Vec, right: Vec) -> float:
    return math.dist(left, right)
