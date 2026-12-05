"""Record or export complete simulator flights for the Tello player's method A."""

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from contracts.api import game_to_room, log_schema, room_to_game
from fixedwing.api import DEFAULT_CHECKPOINT, SEA_LEVEL_BANK, DeckPool
from policy.api import FixedWingTeacher, QuadTeacher, observe
from policy.api import load as load_brain
from quadcopter.api import FittedQuad, QuadConfig
from sim.api import SIM_VERSION, GameEnv, load_config
from sim.replay import read_episode
from sim.tools import replay_viewer
from sim.world.atmosphere import isa_rho

ROOT = Path(__file__).resolve().parents[2]
TELLO = ROOT / "real/tello/alloy_hackathon_drone"
DEFAULT_SCENARIO = ROOT / "sim/scenarios/stage.json"
POSITION = ("x", "y", "z")
SIDES = ("fixedwing", "quad")
STARTER_PATH_COUNT = 6  # Job AC starter set.


@torch.no_grad()
def record(args):
    cfg = load_config(args.config)
    if not cfg.start.tello_stage or cfg.logging.hz != cfg.clock.hz:
        raise ValueError("stage generation requires Tello stage geometry and physics-rate logging")
    players = {"fixedwing": FixedWingTeacher(), "quad": QuadTeacher()}
    policies = {side: type(player).__name__ for side, player in players.items()}
    if args.checkpoint is not None:
        brain = load_brain(args.checkpoint, device=args.device, sim_version=SIM_VERSION)
        with args.checkpoint.open("rb") as handle:
            policies[brain.side] = {
                "checkpoint": args.checkpoint.name,
                "sha256": file_digest(handle, "sha256").hexdigest(),
            }
        players[brain.side] = brain

    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / "policies.json").write_text(json.dumps(policies, indent=2) + "\n")
    pool = DeckPool.load(
        args.device,
        checkpoint=args.aero_checkpoint,
        bank=SEA_LEVEL_BANK,
        rho=isa_rho(0.0),
        dt=cfg.clock.dt,
        cfg=cfg.pool,
    )
    quad = FittedQuad(QuadConfig(), args.n, args.device)
    env = GameEnv(
        cfg,
        args.n,
        args.device,
        args.seed,
        pool=pool,
        quad=quad,
        auto_reset=False,
        log_mask=torch.ones(args.n, dtype=torch.bool, device=args.device),
        log_dir=args.run_dir,
    )
    print(f"Recording {args.n} stage episodes with {len(pool.bank)} gated designs", flush=True)
    try:
        views = env.reset()
        memories = dict.fromkeys(SIDES)
        for _ in range(math.ceil(env.timeout_tick / cfg.clock.ticks_per_step)):
            goals = []
            for side in SIDES:
                dist, _, memories[side] = players[side].act(observe(views, side), memories[side])
                goals.append(dist.goal(dist.mode()))
            views, _, done, _ = env.step(*goals, shaping_scale=0.0)
            if bool(done.all()):
                break
    finally:
        env.close()


def truth_by_tick(streams, body, hz):
    samples = {}
    for row in streams:
        if row["body"] == body and row["kind"] == "truth":
            if any(row[key] is None or not math.isfinite(row[key]) for key in log_schema.TRAJECTORY_COLUMNS):
                raise ValueError(f"nonfinite {body} truth")
            tick = round(row["t"] * hz)
            clock_time = tick / hz
            if abs(row["t"] - clock_time) > math.ulp(clock_time):
                raise ValueError(f"off-clock {body} truth sample")
            if tick in samples:
                raise ValueError(f"duplicate {body} truth tick")
            samples[tick] = {key: row[key] for key in log_schema.TRAJECTORY_COLUMNS}
    return samples


def flight_turn_deg(rows):
    headings = [math.atan2(row["vy"], row["vx"]) for row in rows if row["vx"] or row["vy"]]
    return math.degrees(sum(abs(math.remainder(b - a, math.tau)) for a, b in pairwise(headings)))


def read_path(path, min_height_room_m):
    header, streams = read_episode(path)
    cfg = header["manifest"]["config"]
    clock = cfg["clock"]
    hz, stride = clock["hz"], clock["ticks_per_step"]
    log_hz = cfg["logging"]["hz"]
    if log_hz not in (hz, hz // stride):
        raise ValueError("recording must use the brain or physics clock")
    end = round(header["t_end"] * hz)
    brain_ticks = [*range(0, end, stride), end]
    native_ticks = range(end + 1) if log_hz == hz else brain_ticks
    wing = truth_by_tick(streams, "fixedwing", hz)
    quad = truth_by_tick(streams, "quad", hz)
    if sorted(wing) != list(native_ticks) or wing.keys() != quad.keys():
        raise ValueError("missing or unsynchronized truth from launch through the terminal tick")
    closest_m, closest_tick = min(
        (math.dist([wing[t][k] for k in POSITION], [quad[t][k] for k in POSITION]), t) for t in native_ticks
    )
    policies = path.parent.parent / "policies.json"
    episode_id = header["episode_id"]
    rows = [wing[t] for t in brain_ticks]
    stage = cfg["start"].get("tello_stage", False)
    path_header = {
        "sim_version": header["sim_version"],
        "manifest_hash": header["manifest_hash"],
        "seed": header["seed"],
        "episode_id": episode_id,
        "design_hash": header["design_hash"],
        "map": header["terrain_id"],
        "scenario": "tello_stage" if stage else None,
        "outcome": header["outcome"],
        "winner": header["winner"],
        "reason": header["reason"],
        "policy": header.get("policy") or (json.loads(policies.read_text()) if policies.is_file() else "unrecorded"),
        "quad_outcome": header["outcome_est"],
        "quad_model": header["quad_version"],
        "closest_approach": {"game_m": closest_m, "t": wing[closest_tick]["t"], "sample_hz": log_hz},
        "collision_radius_sum_game_m": sum(replay_viewer.collision_radii(header).values()),
        "fixedwing_turn_deg": flight_turn_deg(rows),
        "t_end": header["t_end"],
    }
    envelope_issues = Counter()
    if stage:
        room = cfg["world"]["room"]
        half = room_to_game(room["half_width_m"])
        floor = room_to_game(min_height_room_m)
        ceiling = room_to_game(room["max_z_m"])
        for row in wing.values():
            if max(abs(row["x"]), abs(row["y"])) > half:
                envelope_issues["stage wall"] += 1
            if row["z"] < floor:
                envelope_issues["stage floor"] += 1
            if row["z"] >= ceiling:
                envelope_issues["stage sim ceiling"] += 1
    return {"header": path_header, "frame": "game", "trajectory": rows}, envelope_issues


def failure_reason(message):
    for phrase, label in (
        ("outside the room fence", "player wall"),
        ("(P2)", "player floor"),
        ("below the ceiling limit", "player measured ceiling"),
        ("outside the SDK go range", "player speed"),
        ("needs at least two points", "path too short"),
        ("so go cannot fly it", "player SDK segmentation"),
    ):
        if phrase in message:
            return label
    return message


@dataclass
class PassingPath:
    episode: Path
    name: str
    candidate: Path
    header: dict
    height_m: tuple[float, float]
    speed_m_s: tuple[float, float]


def export_paths(paths, args):
    # The standalone player resolves its sibling config and segments by their local names.
    sys.path.insert(0, str(TELLO))
    from config import load_config as load_room_setup
    from trajectory import MIN_PATH_HEIGHT_M, load_trajectory

    setup = load_room_setup(args.room)
    if setup.ceiling_m is None or setup.ceiling_clearance_m is None or not setup.clearance_reason:
        print("Room ceiling or clearance is OPEN; the measured ceiling check is pending.")
    if setup.axis is None:
        print("Room axis map is OPEN; the method A SDK segment check is pending.")
    passed = []
    by_path, by_point, outcomes = Counter(), Counter(), Counter()
    names = set()
    with TemporaryDirectory(prefix="tello-candidates-") as tmp:
        for episode in paths:
            try:
                payload, envelope_issues = read_path(episode, MIN_PATH_HEIGHT_M)
            except ValueError as exc:
                by_path[str(exc)] += 1
                print(f"Rejected {episode}: {exc}")
                continue
            header = payload["header"]
            outcomes[header["outcome"]] += 1
            lane, counter = header["episode_id"]
            name = f"{header['map']}-{header['seed']}-{lane}-{counter}"
            if name in names:
                raise ValueError(f"duplicate episode identity {name}; export these runs separately")
            names.add(name)
            candidate = Path(tmp) / f"{name}.json"
            candidate.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            checked = load_trajectory(candidate, setup, "A")
            issues = envelope_issues + Counter(map(failure_reason, checked.file_failures))
            if issues:
                by_path.update(issues.keys())
                by_point.update(issues)
                continue
            heights = [sample.pos[2] for sample in checked.samples]
            speeds = [sample.speed_m_s for sample in checked.samples]
            passed.append(
                PassingPath(episode, name, candidate, header, (min(heights), max(heights)), (min(speeds), max(speeds)))
            )

        selected = starter_set(passed) if args.starter_set else passed
        if selected:
            args.out.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.out, prefix=".tello-export-") as pending:
                for item in selected:
                    staged = Path(pending) / item.candidate.name
                    staged.write_bytes(item.candidate.read_bytes())
                    staged.replace(args.out / staged.name)
            if args.replay:
                write_replay(args.replay, selected)
        print(f"{len(passed)}/{len(paths)} passed; exported {len(selected)} from {dict(outcomes)}")
        print("Rejected episodes by reason (reasons can overlap):", dict(by_path))
        print("Failure occurrences by reason:", dict(by_point))
        for item in selected:
            h = item.header
            print(
                f"{item.name} {h['outcome']} {h['t_end']:.2f}s, height {item.height_m}, speed {item.speed_m_s}, "
                f"turn {h['fixedwing_turn_deg']:.1f}°, closest {game_to_room(h['closest_approach']['game_m']):.3f} m"
            )
    return bool(selected)


def starter_set(passed):
    """Select two reaches, two close passes and two longer turns when available."""
    noncontact = [
        item
        for item in passed
        if item.header["outcome"] in ("reached", "timeout")
        and item.header["closest_approach"]["game_m"] > item.header["collision_radius_sum_game_m"]
    ]
    # Method A breaks a go segment when speed changes rounded cm/s bins.
    # Low speed variation makes the direct reaches better first playback candidates.
    reaches = sorted(
        (item for item in noncontact if item.header["outcome"] == "reached"),
        key=lambda item: (item.speed_m_s[1] - item.speed_m_s[0], item.header["fixedwing_turn_deg"]),
    )
    closest = sorted(noncontact, key=lambda item: item.header["closest_approach"]["game_m"])
    turns = sorted(noncontact, key=lambda item: (-item.header["fixedwing_turn_deg"], -item.header["t_end"]))
    selected = []
    for ranking in (reaches, closest, turns):
        selected.extend([item for item in ranking if item not in selected][:2])
    selected.extend([item for item in noncontact if item not in selected][: STARTER_PATH_COUNT - len(selected)])
    return selected


def write_replay(output, selected):
    episodes, terrains = [], {}
    for item in selected:
        episode, terrain = replay_viewer.load_episode(item.episode, item.name)
        if item.header["scenario"] == "tello_stage" and episode["legacy_tag"]:
            # Stage logs follow the sphere judge. Native headers omit the radius columns.
            episode["legacy_tag"] = False
            episode["events"] = [event for event in episode["events"] if event["kind"] != "inferred"]
            for event in episode["events"]:
                if event["kind"] == "legacy":
                    event["kind"] = "hit"
        episodes.append(episode)
        bounds = replay_viewer.visible_bounds(episode)
        extent = max(abs(v) for axis in bounds[:2] for v in axis) + episode["half_width"]
        key = episode["terrain_key"]
        if key not in terrains or extent > terrains[key][1]:
            terrains[key] = (terrain, extent)
    output.parent.mkdir(parents=True, exist_ok=True)
    replay_viewer.build_html(
        output, episodes, {key: replay_viewer.terrain_mesh(*data) for key, data in terrains.items()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--n", type=int, help="record this many stage episodes")
    mode.add_argument("--recorded", type=Path, help="recorded run, episodes directory or single episode")
    parser.add_argument("--config", type=Path, default=DEFAULT_SCENARIO, help="sim stage configuration")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/tello-stage"), help="new directory for native logs")
    parser.add_argument("--checkpoint", type=Path, help="optional policy checkpoint for one side")
    parser.add_argument("--aero-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--room", type=Path, default=TELLO / "room.json")
    parser.add_argument("--out", type=Path, default=TELLO / "trajectories")
    parser.add_argument("--replay", type=Path, help="build an offline replay of exactly the exported episodes")
    parser.add_argument("--starter-set", action="store_true", help="choose up to six varied passes")
    args = parser.parse_args()
    if args.recorded and args.checkpoint:
        parser.error("--checkpoint is only used when generating episodes with --n")
    try:
        if args.n is not None:
            if args.n < 1:
                parser.error("--n must be positive")
            torch.set_num_threads(2)  # Same CPU setting as sim.bench.
            record(args)
        paths = replay_viewer.find_episodes(args.recorded if args.recorded else args.run_dir)
        if args.n is not None and len(paths) != args.n:
            raise RuntimeError(f"expected {args.n} completed episodes, found {len(paths)}")
        return 0 if export_paths(paths, args) else 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
