"""Export the fixed-wing's room-footprint trajectory for real/tello."""

import argparse
import json
from pathlib import Path

from contracts.api import log_schema, room_to_game

from .config import config_from_dict
from .replay import read_episode


def export_scenario(episode_dir, output):
    """Keep the last contiguous in-footprint interval in game ENU units."""
    header, streams = read_episode(episode_dir)
    room = config_from_dict(header["manifest"]["config"]).world.room
    half = room_to_game(room.half_width_m)
    points = sorted(
        (row for row in streams if row["body"] == "fixedwing" and row["kind"] == "truth"), key=lambda row: row["t"]
    )
    current, last = [], []
    for row in points:
        if max(abs(row["x"]), abs(row["y"])) <= half:
            current.append({key: row[key] for key in log_schema.TRAJECTORY_COLUMNS})
        elif current:
            last, current = current, []
    trajectory = current or last
    if not trajectory:
        raise ValueError("the episode never entered the room footprint")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"header": header, "frame": "game", "trajectory": trajectory}, indent=2, allow_nan=False) + "\n"
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(export_scenario(args.episode_dir, args.output))


if __name__ == "__main__":
    main()
