"""Read-only Tello status for the shared stage process and offline consumers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class FlyerState(Protocol):
    @property
    def connected(self) -> bool: ...

    @property
    def flying(self) -> bool: ...

    @property
    def battery(self) -> int | None: ...


class StatusSource(Protocol):
    def state(self) -> FlyerState: ...


@dataclass(frozen=True)
class TelloStatus:
    """Driver-reported flags and battery percentage from one snapshot."""

    connected: bool
    flying: bool
    battery_pct: int | None


def read_status(source: StatusSource) -> TelloStatus:
    """Sample an existing TelloFlyer instance or an offline source."""
    state = source.state()
    return TelloStatus(state.connected, state.flying, state.battery)
