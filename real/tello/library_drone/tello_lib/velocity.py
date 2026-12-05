"""Convert body-frame metres/second commands into Tello RC stick values.

Matches ``hoop_state.rc_from_velocity`` in the drone project so a later
policy that outputs (right, forward, up) in m/s can reuse the same scale.
"""

from __future__ import annotations


def rc_from_velocity(vx: float, vy: float, vz: float) -> tuple[int, int, int]:
    """Body stick from a metres-per-second command. Each axis stays inside 60.

    ``vx`` is right, ``vy`` is forward, ``vz`` is up. ±0.5 m/s maps to ±40 stick.
    """

    def axis(value: float) -> int:
        stick = max(-60.0, min(60.0, (float(value) / 0.5) * 40.0))
        return int(stick)

    return (axis(vx), axis(vy), axis(vz))


def clamp_stick(value: int) -> int:
    return max(-100, min(100, int(value)))
