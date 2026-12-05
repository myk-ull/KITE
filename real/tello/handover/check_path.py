"""Check exported trajectory samples against the measured room and command limits."""

import argparse
import json
import math
from pathlib import Path

from contracts.frames import game_to_room, game_velocity_to_room
from contracts.log_schema import TRAJECTORY_COLUMNS


def check_path(export, *, x_bounds, y_bounds, ceiling, clearance, speed_bounds):
    if not isinstance(export, dict) or export.get("frame") != "game" or not isinstance(export.get("header"), dict):
        raise ValueError("expected a simulator export with a header and game frame")
    rows = export.get("trajectory")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("a path needs at least two timed samples")
    for bounds in (x_bounds, y_bounds, speed_bounds):
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("each bounds setting must contain a minimum and maximum")
    limits = (*x_bounds, *y_bounds, ceiling, clearance, *speed_bounds)
    if not all(type(value) in (int, float) and math.isfinite(value) for value in limits):
        raise ValueError("room and command limits must be finite")
    if x_bounds[0] >= x_bounds[1] or y_bounds[0] >= y_bounds[1]:
        raise ValueError("each measured room minimum must be below its maximum")
    floor = 1.3  # Tello handoff section 10.6, separated-height rehearsal.
    if clearance <= 0 or ceiling - clearance <= floor:
        raise ValueError("ceiling and clearance leave no usable flight band")
    if not 0 <= speed_bounds[0] <= speed_bounds[1] or speed_bounds[1] <= 0:
        raise ValueError("invalid command speed range")

    previous = -math.inf
    peak = 0.0
    for index, row in enumerate(rows):
        def reject(reason):
            raise ValueError(f"trajectory[{index}]: {reason}")

        if not isinstance(row, dict):
            reject("expected an object")
        for field in TRAJECTORY_COLUMNS:
            value = row.get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                reject(f"{field} must be a finite number")
        if row["t"] <= previous:
            reject("sample times must increase")
        previous = row["t"]
        x, y, z = (game_to_room(row[key]) for key in ("x", "y", "z"))
        if not (x_bounds[0] <= x <= x_bounds[1] and y_bounds[0] <= y <= y_bounds[1]):
            reject("outside the measured horizontal fence")
        if not floor <= z < ceiling - clearance:
            reject("outside the permitted height band")
        speed = math.hypot(*(game_velocity_to_room(row[key]) for key in ("vx", "vy", "vz")))
        if not speed_bounds[0] <= speed <= speed_bounds[1]:
            reject("sample speed outside the supplied command range")
        peak = max(peak, speed)
    return {"samples": len(rows), "duration_s": previous - rows[0]["t"], "peak_sample_speed_m_s": peak}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    for name in ("x-bounds", "y-bounds", "speed-bounds"):
        parser.add_argument(f"--{name}", type=float, nargs=2, required=True, metavar=("MIN", "MAX"))
    parser.add_argument("--ceiling", type=float, required=True)
    parser.add_argument("--clearance", type=float, required=True)
    args = vars(parser.parse_args())
    path = args.pop("export")
    try:
        report = check_path(json.loads(path.read_text()), **args)
    except (ValueError, OSError, OverflowError) as error:
        parser.exit(1, f"{path}: {error}\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
