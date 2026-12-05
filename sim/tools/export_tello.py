"""Export terminal in-room windows from GameEnv recordings and check them with the Tello player."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow.parquet as pq

from contracts.frames import RoomConfig, game_to_room, game_velocity_to_room, room_to_game
from contracts.log_schema import TRAJECTORY_COLUMNS

REPO = Path(__file__).resolve().parents[2]
TELLO = REPO / "real/tello/alloy_hackathon_drone"
DEFAULT_OUTPUT = TELLO / "trajectories/sim"
EPISODE_FILES = ("header.parquet", "streams.parquet", "events.parquet")
METHODS = ("A", "B")
POSITION = ("x", "y", "z")
VELOCITY = ("vx", "vy", "vz")


def find_episodes(inputs):
    episodes = set()
    for root in inputs:
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"{root} is not an episode directory or recording root")
        found = {p.parent for p in root.rglob("*.parquet") if p.name in EPISODE_FILES}
        if not found:
            raise ValueError(f"{root} contains no GameEnv episode files")
        episodes.update(found)
    return sorted(episodes)


def path_label(path):
    return path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else path.as_posix()


def output_path(episode):
    if episode.is_relative_to(REPO):
        return Path("paths") / episode.relative_to(REPO).with_name(f"{episode.name}.json")
    key = sha256(str(episode).encode()).hexdigest()
    return Path("external-paths") / key / f"{episode.name}.json"


def read_tracks(path):
    table = pq.read_table(
        path,
        columns=["body", *TRAJECTORY_COLUMNS],
        filters=[("frame", "=", "game"), ("kind", "=", "truth")],
    )
    tracks = {body: [] for body in ("fixedwing", "quad", "marker")}
    for row in table.to_pylist():
        body = row.pop("body")
        if body in tracks:
            tracks[body].append(row)
    for body, rows in tracks.items():
        if not rows:
            raise ValueError(f"missing {body} truth in the game frame")
        if any(value is None or not math.isfinite(value) for row in rows for value in row.values()):
            raise ValueError(f"{body} game truth contains a missing or nonfinite value")
        rows.sort(key=lambda row: row["t"])
        if any(a["t"] >= b["t"] for a, b in itertools.pairwise(rows)):
            raise ValueError(f"{body} game truth has duplicate times")
    return tracks


def terminal_window(fixedwing, end_s):
    if fixedwing[-1]["t"] != end_s:
        raise ValueError("fixed-wing truth has no terminal sample matching header t_end")
    # The Tello player checks the shared RoomConfig fence (plan-sim §8.2).
    half_game_m = room_to_game(RoomConfig().half_width_m)
    inside = [max(abs(row["x"]), abs(row["y"])) <= half_game_m for row in fixedwing]
    if not any(inside):
        raise ValueError("fixed-wing never entered the horizontal room fence")
    if not inside[-1]:
        raise ValueError("fixed-wing finished outside the horizontal room fence")
    start = 1 + max((index for index, valid in enumerate(inside) if not valid), default=-1)
    return fixedwing[start:]


def rebase(rows, start_s, lift_game_m=0.0):
    return [dict(row, t=row["t"] - start_s, z=row["z"] + lift_game_m) for row in rows]


def flight_turn_deg(rows):
    """Sum angles between successive nonzero truth velocities in 3D."""
    velocities = np.array([[row[key] for key in VELOCITY] for row in rows])
    moving = velocities[np.any(velocities != 0.0, axis=1)]
    before, after = moving[:-1], moving[1:]
    angles = np.arctan2(np.linalg.norm(np.cross(before, after), axis=1), np.sum(before * after, axis=1))
    return float(np.degrees(angles.sum()))


def episode_payload(episode, lift_game_m):
    header_path, streams_path, events_path = (episode / name for name in EPISODE_FILES)
    headers = pq.ParquetFile(header_path).read().to_pylist()
    if len(headers) != 1:
        raise ValueError("header.parquet must have one episode header")
    source_header = headers[0]
    tracks = read_tracks(streams_path)
    # Game ENU and the room share XY, and the marker is at XY=0 (plan-sim §8.1, §8.4).
    if any(row["x"] != 0.0 or row["y"] != 0.0 for row in tracks["marker"]):
        raise ValueError("marker XY differs from the room centre in game truth")
    end_s = source_header["t_end"]
    fixedwing = terminal_window(tracks["fixedwing"], end_s)
    start_s = fixedwing[0]["t"]
    quad = [row for row in tracks["quad"] if start_s <= row["t"] <= end_s]
    if [row["t"] for row in fixedwing] != [row["t"] for row in quad]:
        raise ValueError("fixed-wing and quad truth sample times differ inside the window")

    distances = [math.dist([fw[k] for k in POSITION], [q[k] for k in POSITION]) for fw, q in zip(fixedwing, quad)]
    nearest = min(range(len(distances)), key=distances.__getitem__)
    closest_s = fixedwing[nearest]["t"]
    events = pq.ParquetFile(events_path).read(columns=["t", "event"]).to_pylist()
    window_events = [row for row in events if start_s <= row["t"] <= end_s]
    event_names = {row["event"] for row in window_events}
    # GameEnv's current event schema has no evasion label. Preserve an explicit
    # event from a tagged recording when available, otherwise leave intent unknown.
    evasion_names = {"evasion", "evasion_turn"}
    evasion_logged = any(row["event"] in evasion_names for row in events)
    evasion = bool(evasion_names & event_names) if evasion_logged else None
    manifest = source_header.get("manifest") or {}
    header = {
        "source_episode": path_label(episode),
        "source_episode_id": source_header["episode_id"],
        "map": source_header["terrain_id"],
        "outcome": source_header["outcome"],
        "design_hash": source_header["design_hash"],
        "recorded_hz": (manifest.get("config") or {}).get("logging", {}).get("hz"),
        "window_start_episode_s": start_s,
        "window_end_episode_s": end_s,
        "lift_game_m": lift_game_m,
        "closest_approach": {
            "game_m": distances[nearest],
            "t": closest_s - start_s,
            "t_episode_s": closest_s,
        },
        "contains": {"tagged": "tagged" in event_names, "reached": "reached" in event_names, "evasion": evasion},
        "window_events": window_events,
        "fixedwing_turn_deg": flight_turn_deg(fixedwing),
        "quad_truth": rebase(quad, start_s),
    }
    return {"frame": "game", "header": header, "trajectory": rebase(fixedwing, start_s, lift_game_m)}


def write_json(path, payload):
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def validation_open_items(setup):
    common = []
    if setup.ceiling_m is None or setup.ceiling_clearance_m is None or not setup.clearance_reason:
        common.append("Set ceiling_m, ceiling_clearance_m, and clearance_reason to check ceiling clearance.")
    if setup.axis is None:
        common.append("Set axis from C4 to check method A segments and method B stick commands.")
    rc = []
    if setup.rc_m_per_s_per_stick is None or setup.rc_m_per_s_per_stick <= 0:
        rc.append("Set rc_m_per_s_per_stick from C3 to check the method B SDK range.")
    return {"A": common, "B": common + rc}


def summarize_path(relative_path, payload, failures, open_items):
    header, rows = payload["header"], payload["trajectory"]
    validation = {}
    for method in METHODS:
        issues = failures[method]
        status = "fail" if issues else "provisional" if open_items[method] else "pass"
        validation[method] = {"status": status, "file_failures": issues}
    contains = header["contains"]
    return {
        "path": relative_path.as_posix(),
        "source_episode": header["source_episode"],
        "source_episode_id": header["source_episode_id"],
        "map": header["map"],
        "outcome": header["outcome"],
        "samples": len(rows),
        "duration_s": rows[-1]["t"],
        "max_speed_room_m_s": game_velocity_to_room(max(math.hypot(*(row[k] for k in VELOCITY)) for row in rows)),
        "height_range_room_m": [
            game_to_room(min(row["z"] for row in rows)),
            game_to_room(max(row["z"] for row in rows)),
        ],
        "contains": contains,
        "closest_approach": header["closest_approach"],
        "interest_score": {
            "event_count": sum(value is True for value in contains.values()),
            "closest_approach_game_m": header["closest_approach"]["game_m"],
            "fixedwing_turn_deg": header["fixedwing_turn_deg"],
        },
        "validation": validation,
    }


def sort_key(row):
    statuses = [item["status"] for item in row["validation"].values()]
    score = row["interest_score"]
    return (
        -statuses.count("pass"),
        -statuses.count("provisional"),
        -score["event_count"],
        score["closest_approach_game_m"],
        -score["fixedwing_turn_deg"],
        row["path"],
    )


def failure_reason(message):
    for fragment, label in (
        ("is outside the room fence", "outside room fence"),
        ("is below", "below P2 floor"),
        ("ceiling limit", "at or above ceiling"),
        ("SDK go range", "outside SDK go speed range"),
        ("needs rc outside", "outside SDK rc range"),
        ("dead zone", "segment violates SDK go distance limits"),
    ):
        if fragment in message:
            return label
    return message.rstrip(".")


def method_cell(validation):
    if not validation["file_failures"]:
        return validation["status"]
    counts = Counter(map(failure_reason, validation["file_failures"]))
    return "<br>".join(f"{reason} ({count})" for reason, count in sorted(counts.items()))


def write_summary(output, summary):
    write_json(output / "summary.json", summary)
    lines = [
        "# Tello trajectory export",
        "",
        (
            f"Exported {len(summary['paths'])} of {summary['episodes']} episodes with a "
            f"{summary['lift_game_m']:g} game m height offset. Room setup `{summary['room_config']}`."
        ),
        "",
        (
            "`Pass` means all file checks were available and passed. `Provisional` means the player returned "
            "no file failures with the available room measurements. Flight configuration is listed separately."
        ),
        "",
        "| Method | Pass | Provisional | Fail |",
        "| --- | ---: | ---: | ---: |",
    ]
    for method, counts in summary["method_totals"].items():
        lines.append(f"| {method} | {counts['pass']} | {counts['provisional']} | {counts['fail']} |")
    if summary["room_open_items"]:
        lines.extend(["", "## OPEN room setup", "", *(f"- {note}" for note in summary["room_open_items"])])
    lines.extend(
        [
            "",
            "## Paths",
            "",
            (
                "Sorted by method passes, then provisional passes, then interest. Interest favours more distinct recorded "
                "tag, reach, or evasion event types, a closer simulated quad pass, and more 3D flight-direction change. "
                "`?` means the recording has no evasion label. Turn angle measures motion only."
            ),
            "",
            (
                "| # | Path | Outcome | Duration (s) | Max speed (room m/s) | Height (room m) | "
                "In-window events | Closest (game m at window s) | Turn (°) | A | B |"
            ),
            "| ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |",
        ]
    )
    for index, row in enumerate(summary["paths"], 1):
        low, high = row["height_range_room_m"]
        closest = row["closest_approach"]
        score = row["interest_score"]
        flags = [key for key, present in row["contains"].items() if present]
        if row["contains"]["evasion"] is None:
            flags.append("evasion ?")
        link = f"[{row['map']}/{Path(row['path']).stem}]({quote(row['path'])})"
        lines.append(
            f"| {index} | {link} | {row['outcome']} | {row['duration_s']:.2f} | {row['max_speed_room_m_s']:.3f} | "
            f"{low:.3f}–{high:.3f} | {', '.join(flags)} | {closest['game_m']:.2f} at {closest['t']:.2f} | "
            f"{score['fixedwing_turn_deg']:.1f} | {method_cell(row['validation']['A'])} | "
            f"{method_cell(row['validation']['B'])} |"
        )
    if summary["skipped"]:
        lines.extend(["", "## Skipped episodes", ""])
        lines.extend(f"- `{row['source_episode']}` — {row['reason']}" for row in summary["skipped"])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path, help="Episode directories or recording roots")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory for paths and summaries")
    parser.add_argument("--config", type=Path, help="Room setup JSON (defaults to the Tello player's room.json)")
    parser.add_argument("--lift", type=float, default=0.0, metavar="GAME_M", help="Constant fixed-wing Z offset")
    args = parser.parse_args(argv)
    if not math.isfinite(args.lift):
        parser.error("--lift must be finite")
    try:
        episodes = find_episodes(args.recordings)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    # The teammate's standalone player uses local bare imports. This offline
    # CLI loads its file checker without importing the player or hardware code.
    sys.path.insert(0, str(TELLO))
    from config import load_config, path_blockers
    from trajectory import load_trajectory

    setup = load_config(args.config)
    open_items = validation_open_items(setup)
    output = args.output.resolve()
    paths, skipped = [], []
    for episode in episodes:
        try:
            payload = episode_payload(episode, args.lift)
        except (OSError, ValueError, KeyError) as exc:
            skipped.append({"source_episode": path_label(episode), "reason": str(exc)})
            continue
        relative_path = output_path(episode)
        path = output / relative_path
        write_json(path, payload)
        # load_trajectory runs the player's file_failures after converting the saved JSON.
        failures = {method: load_trajectory(path, setup, method).file_failures for method in METHODS}
        paths.append(summarize_path(relative_path, payload, failures, open_items))

    paths.sort(key=sort_key)
    totals = {}
    for method in METHODS:
        counts = Counter(row["validation"][method]["status"] for row in paths)
        totals[method] = {status: counts[status] for status in ("pass", "provisional", "fail")}
    summary = {
        "episodes": len(episodes),
        "inputs": [path_label(root.resolve()) for root in args.recordings],
        "room_config": path_label(setup.path.resolve()),
        "lift_game_m": args.lift,
        "room_open_items": path_blockers(setup),
        "validation_open_items": open_items,
        "method_totals": totals,
        "paths": paths,
        "skipped": skipped,
    }
    write_summary(output, summary)
    print(f"Exported {len(paths)} of {len(episodes)} episodes to {path_label(output)}")
    for method, counts in totals.items():
        print(f"Method {method}: {counts['pass']} pass, {counts['provisional']} provisional, {counts['fail']} fail")
    print(f"Summaries: {path_label(output / 'summary.md')} and {path_label(output / 'summary.json')}")


if __name__ == "__main__":
    main()
