"""Export one recorded sim game, uncut, for a physical recreation (user, 2026-12-05).

The Tello flies the fixed-wing's path through the Tello player (`real/tello/alloy_hackathon_drone/player.py`), and the
Crazyflie flies the quad's guarded target stream through Ethan's runner (`external/cfsim/deploy/fly.py --targets`).
Scale: length /50, time x1 (contracts.frames). No proximity cut: the game runs to the sim's own end.

    .venv/bin/python -m sim.tools.export_recreation runs/stage-games-seed-5/episodes/42-0 \
        --out real/tello/alloy_hackathon_drone/trajectories/games/hit-seed5-ep42 --hold 3
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from contracts.log_schema import TRAJECTORY_COLUMNS


def _track(streams, body, kind, frame):
    rows = streams[(streams.body.astype(str) == body) & (streams.kind.astype(str) == kind)
                   & (streams.frame.astype(str) == frame)].drop_duplicates("t").sort_values("t")
    if rows.empty:
        raise ValueError(f"no {body}/{kind}/{frame} stream in the recording")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", type=Path, help="recorded episode directory (header/streams/events parquet)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hold", type=float, default=3.0,
                    help="seconds the Crazyflie holds its start point before the game clock starts (sync margin)")
    ap.add_argument("--tello-hz", type=float, default=10.0, help="Tello path sample rate (sim brain rate, plan-sim §5)")
    ap.add_argument("--crazyflie-lead", type=float, default=0.0,
                    help="seconds the Crazyflie's targets run ahead of the game clock, to cancel its measured response "
                         "lag relative to the sim quad (cfsim twin via deploy.fly --sim: 0.45 s for the round-1 network)")
    args = ap.parse_args()

    header = pq.read_table(args.episode / "header.parquet").to_pylist()[0]
    streams = pq.read_table(args.episode / "streams.parquet").to_pandas()
    events = pq.read_table(args.episode / "events.parquet").to_pylist()

    fw_game = _track(streams, "fixedwing", "truth", "game")
    fw_room = _track(streams, "fixedwing", "truth", "room")
    quad_room = _track(streams, "quad", "truth", "room")
    target_room = _track(streams, "quad", "goal_guarded", "room")

    # Tello: the fixed-wing truth in the game frame at the brain rate, in the player's own format.
    step = max(1, round(1.0 / (args.tello_hz * float(np.median(np.diff(fw_game.t.values))))))
    picks = list(range(0, len(fw_game), step))
    if picks[-1] != len(fw_game) - 1:
        picks.append(len(fw_game) - 1)  # keep the final sample (the hit)
    tello_rows = fw_game.iloc[picks]
    trajectory = [{key: float(row[key]) for key in TRAJECTORY_COLUMNS} for _, row in tello_rows.iterrows()]

    # Crazyflie: guarded target stream at 100 Hz in its takeoff frame (XY from its takeoff mark, Z above the floor).
    # Its takeoff mark is the floor point under the sim quad's start position.
    mark = quad_room[["x", "y"]].values[0]
    start_z = float(quad_room.z.values[0])
    targets = [[0.0, [0.0, 0.0, round(start_z, 4)]]]  # hold at the start point
    # At game time tau the Crazyflie is sent the sim target from tau + lead (the last target holds at the end).
    lead = args.crazyflie_lead
    for _, row in target_room.iterrows():
        tau = float(row.t) - lead
        if tau < 0:
            continue
        targets.append([round(args.hold + tau, 4),
                        [round(float(row.x - mark[0]), 4), round(float(row.y - mark[1]), 4), round(float(row.z), 4)]])
    last = targets[-1][1]
    end = float(target_room.t.values[-1])
    targets.append([round(args.hold + end, 4), last])  # hold the final target to the end of the game

    fw_speed = np.sqrt(fw_room.vx**2 + fw_room.vy**2 + fw_room.vz**2)
    tgt_speed = np.sqrt(target_room.vx**2 + target_room.vy**2 + target_room.vz**2)
    sep = np.linalg.norm(fw_room.set_index("t")[["x", "y", "z"]].join(
        quad_room.set_index("t")[["x", "y", "z"]], rsuffix="_q", how="inner").pipe(
        lambda j: j[["x", "y", "z"]].values - j[["x_q", "y_q", "z_q"]].values), axis=1)
    game = {
        "source": str(args.episode), "outcome": header["outcome"], "t_end_s": float(header["t_end"]),
        "seed": int(header["seed"]), "episode": header["episode_id"], "design_hash": header.get("design_hash"),
        "scale": "room metres = game metres / 50; time unchanged",
        "room_frame": "origin at the stage floor centre, the same axes for both drones (tape them on the floor)",
        "tello_takeoff_mark_room_m": [round(float(v), 3) for v in fw_room[["x", "y"]].values[0]],
        "tello_start_room_m": [round(float(v), 3) for v in fw_room[["x", "y", "z"]].values[0]],
        "crazyflie_takeoff_mark_room_m": [round(float(v), 3) for v in mark],
        "crazyflie_start_height_m": round(start_z, 3),
        "crazyflie_hold_s": args.hold,
        "crazyflie_lead_s": args.crazyflie_lead,
        "tello_height_range_m": [round(float(fw_room.z.min()), 3), round(float(fw_room.z.max()), 3)],
        "tello_speed_range_m_s": [round(float(fw_speed.min()), 3), round(float(fw_speed.max()), 3)],
        "crazyflie_height_range_m": [round(float(target_room.z.min()), 3), round(float(target_room.z.max()), 3)],
        "crazyflie_max_target_speed_m_s": round(float(tgt_speed.max()), 3),
        "closest_centre_distance_room_m": round(float(sep.min()), 3),
        "events": [{"t": round(float(e["t"]), 3), "body": e["body"], "event": e["event"]} for e in events],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tello.json").write_text(json.dumps(
        {"header": game, "frame": "game", "trajectory": trajectory}, indent=1) + "\n")
    (args.out / "crazyflie_targets.json").write_text(json.dumps(targets) + "\n")
    (args.out / "game.json").write_text(json.dumps(game, indent=1) + "\n")
    print(json.dumps(game, indent=1))
    print(f"tello rows {len(trajectory)}, crazyflie targets {len(targets)}, "
          f"crazyflie flight time needed {math.ceil(targets[-1][0] + 1)} s")


if __name__ == "__main__":
    main()
