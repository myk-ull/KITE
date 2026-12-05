"""Validate and sample simulator trajectories for offline room-frame playback."""

from collections.abc import Sequence
from math import isnan

from contracts.log_schema import TRAJECTORY_COLUMNS



def room_samples(export, **limits):
    """Yield validated room-frame rows, preserving export times in seconds."""
    from contracts.frames import game_to_room, game_velocity_to_room
    from .check_path import check_path

    check_path(export, **limits)
    for row in export["trajectory"]:
        yield {
            "t": row["t"],
            "x": game_to_room(row["x"]),
            "y": game_to_room(row["y"]),
            "z": game_to_room(row["z"]),
            "vx": game_velocity_to_room(row["vx"]),
            "vy": game_velocity_to_room(row["vy"]),
            "vz": game_velocity_to_room(row["vz"]),
        }


def sample_at(rows, t):
    """Return a row at export time t, using the nearest endpoint outside the path.

    Pass a list of room samples for repeated queries. A single-use iterable
    is consumed in full before sampling.
    """
    if isnan(t):
        raise ValueError("playback time must not be NaN")
    if not isinstance(rows, Sequence):
        rows = tuple(rows)
    if not rows:
        raise ValueError("playback requires at least one room sample")

    low, high = 0, len(rows)
    while low < high:
        mid = (low + high) // 2
        if rows[mid]["t"] < t:
            low = mid + 1
        else:
            high = mid
    index = low
    if index == len(rows):
        return rows[-1].copy()
    after = rows[index]
    if index == 0 or t == after["t"]:
        return after.copy()

    before = rows[index - 1]
    fraction = (t - before["t"]) / (after["t"] - before["t"])
    sample = {"t": t}
    for field in TRAJECTORY_COLUMNS[1:]:
        sample[field] = (1 - fraction) * before[field] + fraction * after[field]
    return sample
