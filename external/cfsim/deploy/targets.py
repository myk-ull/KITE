"""Target schedules for the FlightRunner (takeoff frame of each drone, metres; t = seconds since the policy phase
started). A schedule is any callable ``f(t, logs (N, 13)) -> (N, 3)``; ``TargetSchedule`` is the piecewise-constant
one used by the presets and by ``--targets file.json``  ([[t, [x, y, z]], ...] or [[t, [[x,y,z], [x,y,z]]], ...]).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class TargetSchedule:
    def __init__(self, segments, n: int | None = None):
        segs = sorted(((float(t), np.asarray(p, float)) for t, p in segments), key=lambda s: s[0])
        if not segs or segs[0][0] > 0:
            raise ValueError("first target segment must start at t <= 0")
        self.segments = segs
        self.n = n

    def __call__(self, t: float, logs=None) -> np.ndarray:
        n = self.n if self.n is not None else (len(logs) if logs is not None else 1)
        p = self.segments[0][1]
        for ts, q in self.segments:
            if ts <= t:
                p = q
            else:
                break
        return np.broadcast_to(p, (n, 3)).copy()

    def points(self, n: int) -> np.ndarray:
        """All targets (K, n, 3), for the pre-flight fence check."""
        return np.stack([np.broadcast_to(p, (n, 3)) for _, p in self.segments])

    @property
    def duration(self) -> float:
        return self.segments[-1][0]

    def as_list(self):
        return [[t, p.tolist()] for t, p in self.segments]


def preset(name: str, height: float = 0.5, n: int = 2) -> TargetSchedule:
    """Small, conservative presets for first flights (all within 0.5 m of the takeoff point horizontally)."""
    h = float(height)
    if name == "hover":
        return TargetSchedule([(0.0, (0, 0, h))], n)
    if name == "step":            # the task the policy was trained on: target switches
        return TargetSchedule([(0.0, (0, 0, h)), (4.0, (0.5, 0.0, h)), (8.0, (0.0, 0.0, h))], n)
    if name == "square":
        return TargetSchedule([(0.0, (0, 0, h)), (3.0, (0.5, 0, h)), (6.0, (0.5, 0.5, h)), (9.0, (0, 0.5, h)),
                               (12.0, (0, 0, h))], n)
    if name == "updown":
        return TargetSchedule([(0.0, (0, 0, h)), (4.0, (0, 0, h + 0.5)), (8.0, (0, 0, h))], n)
    raise ValueError(f"unknown target preset {name!r}; known: hover, step, square, updown")


PRESETS = ("hover", "step", "square", "updown")


def load(spec: str, height: float = 0.5, n: int = 2) -> TargetSchedule:
    if spec in PRESETS:
        return preset(spec, height, n)
    p = Path(spec)
    if not p.exists():
        raise ValueError(f"--targets {spec!r} is neither a preset {PRESETS} nor a file")
    return TargetSchedule(json.loads(p.read_text()), n)


__all__ = ["TargetSchedule", "preset", "load", "PRESETS"]
