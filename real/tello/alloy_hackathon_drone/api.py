"""Latest TelloTrack for the quad program in this same process.

A read does not wait. ``get`` returns the newest message or None.
The quad loop can call it at 100 Hz.

    import api
    message = api.latest.get()
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

Source = str  # "plan", "deadreckon", or "camera"


@dataclass(frozen=True)
class TelloTrack:
    t: float
    pos: tuple[float, float, float]
    vel: tuple[float, float, float]
    yaw: float
    height_tof: float | None
    source: str
    plan_error: tuple[float, float, float] | None
    battery_pct: float | None
    flying: bool
    link_age_s: float | None
    ok: bool


class LatestTrack:
    """One slot. ``get`` never takes the lock."""

    def __init__(self) -> None:
        self._value: TelloTrack | None = None
        self.stale_s: float | None = None

    def publish(self, message: TelloTrack) -> None:
        self._value = message

    def get(self) -> TelloTrack | None:
        message = self._value
        if message is None or message.t is None:
            return message
        age = time.monotonic() - message.t
        ok = message.ok
        stale = self.stale_s
        if stale is not None and age > stale:
            ok = False
        return replace(message, link_age_s=age, ok=ok)


latest = LatestTrack()
