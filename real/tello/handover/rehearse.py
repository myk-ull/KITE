"""Preview a room path or join a completed Tello recording with its planned trajectory."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from .flight_log import FlightLog
from .playback import room_samples, sample_at
from .track import TelemetryCalibration, reconstruct_track


def preview(rows, mode):
    """Yield timestamped display samples in export time. No link to a drone."""
    if mode == "waypoints":
        yield from rows
        return
    # Handoff 10.9 specifies approximately 20 Hz for the velocity stream.
    start, end = rows[0]["t"], rows[-1]["t"]
    for tick in range(math.ceil((end - start) * 20)):
        stamp = start + tick / 20
        if stamp < end:
            yield sample_at(rows, stamp)
    yield rows[-1]


def read_capture(path):
    events = []
    with path.open(encoding="utf-8") as capture:
        for number, line in enumerate(capture, 1):
            try:
                row = json.loads(line)
                kind = row.get("kind", "state")
                payload = row["payload"] if "kind" in row else {k: v for k, v in row.items() if k != "t"}
                if kind not in ("state", "command", "reply", "plan") or not isinstance(payload, dict):
                    raise ValueError("expected state, command, reply or plan")
                t = row["t"]
                if type(t) not in (float, int) or not math.isfinite(t):
                    raise ValueError("expected a finite capture timestamp")
                events.append((kind, t, payload))
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
    return events


def review(export, rows, config, recording, output):
    events = read_capture(recording)
    packets = [dict(payload, t=t) for kind, t, payload in events if kind == "state"]
    if not packets:
        raise ValueError("capture contains no state packets")
    embedded = [event for event in events if event[0] == "plan"]
    if len(embedded) > 1:
        raise ValueError("review requires one playback session")
    start = config["plan_start_t"]
    if embedded:
        _, start, plan = embedded[0]
        # Scripted capture includes the actual lead-in and the laptop start time.
        played = plan["trajectory"]
        if len(played) < len(rows) or played[-len(rows):] != rows:
            raise ValueError("capture plan does not match the supplied simulator export")
        rows = played
        events.remove(embedded[0])
    tracks = reconstruct_track(packets, rows, plan_start_t=start, lag_s=config["lag_s"],
                               initial_pos_m=config["initial_pos_m"],
                               calibration=TelemetryCalibration(**config["calibration"]),
                               max_packet_gap_s=config["max_packet_gap_s"],
                               max_plan_error_m=config["max_plan_error_m"])
    events.insert(0, ("plan", start, {"trajectory": rows, "header": export["header"],
                                      "review_settings": dict(config, plan_start_t=start),
                                      **({"method": plan["method"]} if embedded else {})}))
    events.extend(("track", track.t, asdict(track)) for track in tracks)
    events.sort(key=lambda event: event[1])
    with FlightLog(output) as log:
        for event in events:
            log.write(*event)
    return {"packets": len(packets), "track_rows": len(tracks), "valid_rows": sum(row.ok for row in tracks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    play = sub.add_parser("preview", help="print virtual playback as room-frame JSON Lines")
    analyze = sub.add_parser("review", help="create an annotated log from a completed capture")
    for child in (play, analyze):
        child.add_argument("export", type=Path)
        child.add_argument("settings", type=Path)
    play.add_argument("--mode", choices=("waypoints", "velocity"), default="waypoints")
    analyze.add_argument("recording", type=Path)
    analyze.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        export = json.loads(args.export.read_text())
        settings = json.loads(args.settings.read_text())
        rows = list(room_samples(export, **settings["limits"]))
        if args.operation == "preview":
            for row in preview(rows, args.mode):
                print(json.dumps(row, allow_nan=False))
        else:
            report = review(export, rows, settings["review"], args.recording, args.output)
            print(json.dumps(report))
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
