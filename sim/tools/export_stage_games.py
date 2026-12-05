"""Verify native stage recordings by re-flight and export paired stage paths."""

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import torch

from contracts.api import (
    CONTRACT_VERSION,
    LENGTH_SCALE,
    QUAD_GOAL_SPEED_MPS,
    STAGE_SEPARATION_M,
    TIME_SCALE,
    RoomConfig,
    game_goal_to_room,
    game_to_room,
    game_velocity_to_room,
    log_schema,
    messages,
    proximity_guard,
)
from contracts.guard import STAGE_GUARD_HORIZON_S
from fixedwing.api import DEFAULT_CHECKPOINT, SEA_LEVEL_BANK, DeckPool
from quadcopter.api import FittedQuad, QuadConfig
from sim.api import SIM_VERSION, GameEnv
from sim.config import config_from_dict
from sim.replay import read_episode
from sim.tools import replay_viewer
from sim.tools.export_tello_path import DEFAULT_SCENARIO, TELLO, failure_reason, flight_turn_deg, record

XYZ = ("x", "y", "z")
POSE = (*XYZ, "vx", "vy", "vz")
QUAT = ("qw", "qx", "qy", "qz")
RATES = ("gyro_x_dps", "gyro_y_dps", "gyro_z_dps")
ANGLES = ("roll_deg", "pitch_deg", "yaw_deg")
CONTROLS = tuple(f"surface_{i}_rad" for i in range(1, 7)) + ("throttle",)
WING = (*POSE, *QUAT, "airspeed_m_s", "alpha_rad", "beta_rad", "load_factor", *CONTROLS)
QUAD_COLUMNS = (
    "t_s",
    "phase",
    *(f"est_{field}" for field in (*POSE, *ANGLES, *RATES, "vbat")),
    *(f"target_{field}" for field in POSE),
    "cmd_roll_deg",
    "cmd_pitch_deg",
    "cmd_yawrate_dps",
    "cmd_thrust",
    "telemetry_age_s",
    *(f"truth_{field}" for field in (*POSE, *ANGLES)),
)
TRACKS = (("fixedwing", "truth"), ("quad", "truth"), ("quad", "estimate"), ("marker", "truth"))
SCORE_EVENTS = {"hit": "tagged", "reach": "reached"}
DEFAULT_OUT = TELLO / "trajectories/games"
MIN_GAMES = 6  # Job AF deliverable range.
MAX_GAMES = 10


class TickCapture:
    """GameEnv logger interface. Each row is copied on device before the next tick."""

    FIELDS = (
        ("wing", len(WING)),
        ("quad", 6),
        ("estimate", 6),
        ("marker", 3),
        ("quad_room", 6),
        ("quad_rpy", 3),
        ("telemetry", 13),
        ("action", 4),
        ("age", 1),
        ("target", 6),
    )

    def __init__(self, env, lanes):
        self.lanes = torch.as_tensor(lanes, device=env.device)
        # The last brain step can include inactive ticks after the terminal tick.
        clock = env.cfg.clock
        capacity = math.ceil(env.timeout_tick / clock.ticks_per_step) * clock.ticks_per_step + 1
        self.data = torch.empty(
            (capacity, len(lanes), sum(size for _, size in self.FIELDS)), device=env.device, dtype=torch.float32
        )
        self.events = torch.zeros((capacity, len(lanes), len(SCORE_EVENTS)), device=env.device, dtype=torch.bool)
        self.event_ids = torch.tensor(
            [messages.EVENT_NAMES.index(event) for event in SCORE_EVENTS.values()], device=env.device
        )
        self.index = 0

    def record(self, env, _active, _fw_input):
        fw, quad = env.fw.state, env._quad_out
        # The room QuadOut retains the input telemetry and raw action. The game
        # QuadOut carries the truth and estimate actually used by the rules.
        fitted = env.quad.out
        columns = (
            fw.pos,
            fw.vel,
            fw.quat,
            fw.speed[:, None],
            fw.alpha[:, None],
            fw.beta[:, None],
            fw.load[:, None],
            fw.controls,
            quad.truth_pos,
            quad.truth_vel,
            quad.est_pos,
            quad.est_vel,
            env.state.marker,
            fitted.truth_pos,
            fitted.truth_vel,
            fitted.truth_rpy,
            fitted.telemetry,
            fitted.last_action,
            fitted.sample_age[:, None],
            env.state.quad_target,
        )
        self.data[self.index].copy_(torch.cat(columns, dim=-1).index_select(0, self.lanes))
        self.index += 1

    def record_events(self, _env, active, events):
        score = events.index_select(1, self.event_ids) & active[:, None]
        self.events[self.index].copy_(score.index_select(0, self.lanes))

    def finish(self, _env, _ended, _info):
        pass

    def poll(self):
        pass

    def close(self):
        pass

    def read(self):
        columns = self.data[: self.index].cpu().split([size for _, size in self.FIELDS], dim=-1)
        return {
            **dict(zip((key for key, _ in self.FIELDS), columns, strict=True)),
            "events": self.events[: self.index].cpu(),
        }


@dataclass
class Episode:
    path: Path
    header: dict
    samples: dict
    raw_goals: tuple
    events: dict
    end: int
    times: list[int]

    @classmethod
    def read(cls, path, cfg):
        header, streams = read_episode(path)
        hz, stride = cfg.clock.hz, cfg.clock.ticks_per_step
        end = round(header["t_end"] * hz)
        if not 0 < end <= header["manifest"]["timeout_tick"]:
            raise ValueError("terminal tick outside the recorded clock window")
        times = list(range(end + 1)) if cfg.logging.hz == hz else [*range(0, end, stride), end]
        samples = {key: {} for key in TRACKS}
        raw = {"fixedwing": {}, "quad": {}}
        for row in streams:
            key = row["body"], row["kind"]
            if key not in samples and key[1] != "goal_raw":
                continue
            tick = round(row["t"] * hz)
            if abs(row["t"] - tick / hz) > math.ulp(tick / hz):
                raise ValueError("off-clock samples")
            value = [row[field] for field in POSE]
            if key in samples:
                if tick in samples[key]:
                    raise ValueError("duplicate track samples")
                if key == ("fixedwing", "truth"):
                    value.extend(row[field] for field in (*QUAT, "airspeed", "alpha", "beta", "n"))
                    value.extend(row["controls"])
                samples[key][tick] = value
            elif tick > 0 and key[0] in raw:
                step = (tick - 1) // stride
                if step in raw[key[0]] and raw[key[0]][step] != value:
                    raise ValueError("inconsistent raw Goals within a brain step")
                raw[key[0]][step] = value
        steps = list(range(math.ceil(end / stride)))
        if not steps or any(sorted(values) != steps for values in raw.values()):
            raise ValueError("incomplete raw Goals")
        if any(sorted(values) != times for values in samples.values()):
            raise ValueError("incomplete truth, estimate or marker tracks")
        event_rows = pq.read_table(path / "events.parquet", columns=["t", "event"]).to_pylist()
        score = {
            name: sorted({round(row["t"] * hz) for row in event_rows if row["event"] == event})
            for name, event in SCORE_EVENTS.items()
        }
        return cls(
            path,
            header,
            {key: torch.tensor([rows[t] for t in times], dtype=torch.float32) for key, rows in samples.items()},
            tuple(torch.tensor([rows[s] for s in steps], dtype=torch.float32) for rows in raw.values()),
            score,
            end,
            times,
        )

    @property
    def lane(self):
        return self.header["episode_id"][0]

    @property
    def name(self):
        lane, counter = self.header["episode_id"]
        return f"{self.header['terrain_id']}-{self.header['seed']}-{lane}-{counter}"


@dataclass
class Candidate:
    episode: Episode
    header: dict
    events: dict
    wing: torch.Tensor
    wing_room: torch.Tensor
    quad_csv: torch.Tensor
    tello: dict

    @property
    def name(self):
        return self.episode.name


def read_header(path):
    return pq.read_table(path / "header.parquet").to_pylist()[0]


def timeout_and_width(episodes, requested_width):
    first = episodes[0]
    siblings = sorted(first.path.parent.glob("*/header.parquet"))
    lanes = [int(path.parent.name.split("-", 1)[0]) for path in siblings if path.parent.name.split("-", 1)[0].isdigit()]
    minimum = max([episode.lane for episode in episodes] + lanes) + 1
    width = minimum if requested_width is None else requested_width
    if width < minimum:
        raise ValueError(f"batch width {width} is smaller than the recorded lane extent {minimum}")
    return first.header["manifest"]["timeout_tick"], width


@torch.no_grad()
def replay(episodes, args, cfg, pool):
    first = episodes[0].header
    provenance = first["manifest"]
    timeout, width = timeout_and_width(episodes, args.batch_size)
    tick_cfg = replace(cfg, logging=replace(cfg.logging, hz=cfg.clock.hz))
    lanes = [episode.lane for episode in episodes]
    offsets = [0] * width
    designs = [pool.bank[0].item()] * width
    rows, flags = pool.register([episode.header["design"] for episode in episodes])
    for episode, row, valid in zip(episodes, rows.tolist(), flags.all(-1).tolist(), strict=True):
        if not valid or pool.hashes[row] != episode.header["design_hash"]:
            raise ValueError(f"{episode.name}: recorded design does not resolve to its original deck")
        designs[episode.lane] = row
        offsets[episode.lane] = episode.header["episode_id"][1]

    quad = FittedQuad(QuadConfig(), width, args.device)
    env = GameEnv(
        tick_cfg,
        width,
        args.device,
        first["seed"],
        pool=pool,
        quad=quad,
        auto_reset=False,
        episode_offsets=offsets,
        timeout_tick=timeout,
    )
    if (env.pilot.hash, quad.hash) != (first["pilot_hash"], first["quad_hash"]):
        raise ValueError("recording requires a different pilot or fitted quad model")
    if (env.terrain.sha256, env.terrain.datum_m) != (first["terrain_hash"], first["terrain_datum_m"]):
        raise ValueError("recording requires a different terrain")
    if (pool.checkpoint_hash, pool.trust_hash, pool.bank_hash, pool.truth_hash) != (
        provenance["checkpoint_sha256"],
        provenance["trust_sha256"],
        provenance["bank_sha256"],
        provenance["truth_tables_sha256"],
    ):
        raise ValueError("recording requires a different aero checkpoint, trust region or bank")

    stride = cfg.clock.ticks_per_step
    steps = math.ceil(max(episode.end for episode in episodes) / stride)
    goals = torch.zeros((steps, 2, width, 6), dtype=torch.float32)
    for episode in episodes:
        wing, quad_goals = episode.raw_goals
        goals[: len(wing), 0, episode.lane] = wing
        goals[: len(quad_goals), 1, episode.lane] = quad_goals
    goals = goals.to(args.device)
    capture = env.log = TickCapture(env, lanes)
    print(f"Replaying {len(episodes)} episodes from {episodes[0].path.parent} at batch width {width}", flush=True)
    try:
        env.reset(designs=designs)
        for goals_at_step in goals:
            _, _, _, info = env.step(*goals_at_step, shaping_scale=0.0)
    finally:
        env.close()
    results = {
        "batch_width": width,
        "end": info["tick"][lanes].tolist(),
        "outcome": [messages.OUTCOME_NAMES[i] for i in info["outcome"][lanes].tolist()],
        "reason": [messages.REASON_NAMES[i] for i in info["reason"][lanes].tolist()],
    }
    return capture.read(), results


def check_replay(episode, samples, outcome, reason, end):
    marker = torch.cat((samples["marker"], torch.zeros_like(samples["marker"])), dim=-1)
    current = (samples["wing"], samples["quad"], samples["estimate"], marker)
    for key, actual in zip(TRACKS, current, strict=True):
        expected = episode.samples[key]
        recorded = actual[episode.times].contiguous()
        if not torch.equal(recorded.view(torch.int32), expected.view(torch.int32)):
            bad = (recorded.view(torch.int32) != expected.view(torch.int32)).any(dim=-1)
            first = episode.times[bad.nonzero()[0].item()]
            raise ValueError(f"replay mismatch in {' '.join(key)} at tick {first}")
    for index, (event, expected) in enumerate(episode.events.items()):
        if samples["events"][:, index].nonzero().flatten().tolist() != expected:
            raise ValueError(f"replay {event} events differ")
    h = episode.header
    if (end, outcome, reason) != (episode.end, h["outcome"], h["reason"]):
        raise ValueError("replay terminal tick, outcome or reason differs")


def closest_approach(wing_pos, quad_pos, hz):
    """3D continuous minimum of the piecewise-linear synchronized tracks."""
    offset = wing_pos - quad_pos
    if len(offset) == 1:
        return offset[0].norm().item(), 0.0
    delta = offset.diff(dim=0)
    speed2 = delta.square().sum(dim=1)
    denominator = torch.where(speed2 > 0, speed2, 1)
    fraction = (-(offset[:-1] * delta).sum(dim=1) / denominator).clamp(0.0, 1.0)
    distance, interval = (offset[:-1] + fraction[:, None] * delta).norm(dim=1).min(dim=0)
    return distance.item(), (interval.item() + fraction[interval].item()) / hz


def room_violations(track, room, prefix):
    if not torch.isfinite(track).all():
        return {f"{prefix} nonfinite"}
    issues = set()
    if (track[:, :2].abs() > room.half_width_m).any():
        issues.add(f"{prefix} walls")
    if (track[:, 2] < room.min_z_m).any():
        issues.add(f"{prefix} floor")
    if (track[:, 2] > room.max_z_m).any():
        issues.add(f"{prefix} ceiling")
    return issues


def prepare(episode, samples, cfg, candidate_file, load_trajectory, setup):
    h = episode.header
    hz = cfg.clock.hz
    wing = samples["wing"].double()
    wing_room = wing.clone()
    wing_room[:, :6] = game_goal_to_room(wing[:, :6])
    wing_room[:, 10] = game_velocity_to_room(wing[:, 10])
    quad = samples["quad_room"].double()
    target = game_goal_to_room(samples["target"].double())
    if not (torch.isfinite(wing).all() and torch.isfinite(quad).all()):
        return None, {"nonfinite truth"}
    cut_ticks = proximity_guard(quad[:, :3], quad[:, 3:], wing_room[:, :3], wing_room[:, 3:6]).nonzero()
    cut = cut_ticks[0, 0].item() if cut_ticks.numel() else None
    stage_end = episode.end if cut is None else cut
    stage = slice(stage_end + 1)
    stage_min, _ = closest_approach(wing_room[stage, :3], quad[stage, :3], hz)
    room = RoomConfig()
    issues = room_violations(quad[stage], room, "quad truth")
    issues |= room_violations(target[stage], room, "quad target")
    target_speed = target[stage, 3:].norm(dim=-1).max().item()
    speed_limit = game_velocity_to_room(QUAD_GOAL_SPEED_MPS)
    # goal_guard normalizes float32 vectors. Account for IEEE-754 rounding
    # of the three squares, two adds, norm, division and component scaling.
    if target_speed > speed_limit * (1 + 8 * torch.finfo(torch.float32).eps):
        issues.add("quad target speed")
    if stage_min < STAGE_SEPARATION_M:
        issues.add("stage separation")
    if (wing_room[stage, 2] >= cfg.world.room.max_z_m).any():
        issues.add("Tello sim ceiling")

    radii = replay_viewer.collision_radii(h)
    radius_sum = sum(radii.values())
    closest, closest_t = closest_approach(wing[:, :3], samples["quad"][:, :3].double(), hz)
    events = {
        **{name: [tick / hz for tick in ticks] for name, ticks in episode.events.items()},
        "closest_approach": {
            "t_s": closest_t,
            "center_distance_game_m": closest,
            "center_distance_room_m": game_to_room(closest),
            "gap_game_m": closest - radius_sum,
            "gap_room_m": game_to_room(closest - radius_sum),
        },
        "stage_guard_cut": None if cut is None else {"t_s": cut / hz},
    }
    marker = samples["marker"][0].tolist()
    origin = quad[0, :3]
    header = {
        "name": episode.name,
        "map": h["terrain_id"],
        "seed": h["seed"],
        "episode_id": h["episode_id"],
        "outcome": h["outcome"],
        "outcome_s": episode.end / hz,
        "reason": h["reason"],
        "winner": h["winner"],
        "design_hash": h["design_hash"],
        "sim_version": SIM_VERSION,
        "contract_version": CONTRACT_VERSION,
        "recorded_manifest_hash": h["manifest_hash"],
        "sample_hz": hz,
        "recorded_sample_hz": cfg.logging.hz,
        "marker": {
            "game_m": marker,
            "room_m": [game_to_room(value) for value in marker],
            "reach_radius_game_m": cfg.rules.reach_m,
            "reach_radius_room_m": game_to_room(cfg.rules.reach_m),
        },
        "collision_radii": {
            "game_m": {"fixedwing": radii["wing"], "quad": radii["quad"]},
            "room_m": {"fixedwing": game_to_room(radii["wing"]), "quad": game_to_room(radii["quad"])},
        },
        "stage_separation_m": STAGE_SEPARATION_M,
        "stage_guard_horizon_s": STAGE_GUARD_HORIZON_S,
        "stage_end_s": stage_end / hz,
        "stage_min_separation_m": stage_min,
        "quad_target_max_speed_m_s": target_speed,
        "scale": {"length_game_per_room": LENGTH_SCALE, "time_game_per_room": TIME_SCALE},
        "frames": {
            "game_and_room": "Shared ENU axes, origin at stage floor centre. Room uses physical metres.",
            "fixedwing_quaternion": "wxyz, body forward/right/down to ENU in both frames.",
            "quad_runner": "XY from takeoff mark, room-aligned axes, Z above stage floor.",
            "quad_takeoff_xy_room_m": origin[:2].tolist(),
            "quad_sim_reset_room_z_m": origin[2].item(),
        },
    }
    policies = episode.path.parent.parent / "policies.json"
    if policies.is_file():
        header["policies"] = json.loads(policies.read_text())
    tello_rows = [
        dict(zip(log_schema.TRAJECTORY_COLUMNS, (tick / hz, *pose), strict=True))
        for tick, pose in enumerate(wing[stage, :6].tolist())
    ]
    header["fixedwing_stage_turn_deg"] = flight_turn_deg(tello_rows)
    tello = {"header": header, "frame": "game", "trajectory": tello_rows}
    candidate_file.write_text(json.dumps(tello, allow_nan=False), encoding="utf-8")
    checked = load_trajectory(candidate_file, setup, "A")
    issues.update(map(failure_reason, checked.file_failures))

    # Sim telemetry subtracts the full airborne reset XYZ. Ethan's runner
    # uses takeoff-relative XY and a floor-referenced Z.
    runner_offset = torch.stack((origin[0], origin[1], origin.new_zeros(())))
    telem = samples["telemetry"][stage].double().clone()
    telem[:, 2] += origin[2]
    target[stage, :3] -= runner_offset
    quad[stage, :3] -= runner_offset
    quad_csv = torch.cat(
        (
            telem,
            target[stage],
            samples["action"][stage],
            samples["age"][stage],
            quad[stage],
            torch.rad2deg(samples["quad_rpy"][stage].double()),
        ),
        dim=-1,
    )
    if not torch.isfinite(quad_csv).all():
        issues.add("nonfinite quad telemetry or command")
    if issues:
        return None, issues
    return Candidate(episode, header, events, wing, wing_room, quad_csv, tello), issues


def select_games(passed, count):
    def gap(c):
        return c.events["closest_approach"]["gap_room_m"]

    def turn(c):
        return c.header["fixedwing_stage_turn_deg"]

    reaches = [c for c in passed if c.header["outcome"] == "reached"]
    # Reserve two choices per requested class, then fill unused slots by turn or gap.
    rankings = (
        ("simulated hit", sorted((c for c in passed if c.events["hit"]), key=gap), 2),
        ("stage guard cut", sorted((c for c in passed if c.events["stage_guard_cut"]), key=gap), 2),
        ("reach with a turn", sorted(reaches, key=lambda c: (-turn(c), c.name)), 2),
        ("closest non-contact pass", sorted((c for c in passed if gap(c) > 0), key=gap), 2),
        ("reach with a turn", sorted(reaches, key=lambda c: (-turn(c), c.name)), count),
        ("closest non-contact pass", sorted((c for c in passed if gap(c) > 0), key=gap), count),
        ("simulated hit", sorted((c for c in passed if c.events["hit"]), key=gap), count),
    )
    selected = {}
    for label, ranking, slots in rankings:
        fresh = [c for c in ranking if c.name not in selected]
        for candidate in fresh[: min(slots, count - len(selected))]:
            candidate.header["selection"] = label
            selected[candidate.name] = candidate
    return list(selected.values())


def write_game(path, game):
    path.mkdir()
    hz = game.header["sample_hz"]
    (path / "game.json").write_text(
        json.dumps(
            {"header": game.header, "stage_end_s": game.header["stage_end_s"], "events": game.events},
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (path / "tello.json").write_text(json.dumps(game.tello, allow_nan=False) + "\n", encoding="utf-8")
    with (path / "fixedwing.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("t", *(f"{frame}_{field}" for frame in ("game", "room") for field in WING)))
        for tick, (game_row, room_row) in enumerate(zip(game.wing.tolist(), game.wing_room.tolist(), strict=True)):
            writer.writerow((tick / hz, *game_row, *room_row))
    with (path / "quad.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(QUAD_COLUMNS)
        for tick, row in enumerate(game.quad_csv.tolist()):
            writer.writerow((tick / hz, "policy", *row))


def write_replay(output, games):
    episodes, terrains = [], {}
    for game in games:
        episode, terrain = replay_viewer.load_episode(game.episode.path, game.name)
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


def group_episodes(paths):
    groups = {}
    for path in paths:
        header = read_header(path)
        _, counter = header["episode_id"]
        parent = path.parent.resolve()
        key = parent, header["manifest_hash"], header["seed"], counter
        groups.setdefault(key, []).append((path, header))
    return groups.values()


def export(paths, args):
    import sys

    # The standalone player imports its sibling config and segments by name.
    sys.path.insert(0, str(TELLO))
    from config import AxisMap
    from config import load_config as load_room_setup
    from trajectory import load_trajectory

    setup = load_room_setup(args.room)
    if setup.axis is None:
        # The compiler evaluates go/curve commands at yaw zero. All supported
        # mappings are signed permutations, and the SDK's geometry checks
        # are invariant under permutations and sign flips of these axes.
        east, north, up = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        right = (0.0, -1.0, 0.0)
        reference = AxisMap(
            go_x=east,
            go_y=north,
            go_z=up,
            rc_forward=east,
            rc_right=right,
            rc_up=up,
            yaw_sign=1,
            go_frame="takeoff",
            cw="right",
            labels={},
        )
        setup = replace(setup, axis=reference)
        print("OPEN: measured Tello axis map; checking method A segment geometry in the room axes.")
    if setup.ceiling_m is None or setup.ceiling_clearance_m is None or not setup.clearance_reason:
        print("OPEN: measured Tello ceiling/clearance; using stage sim ceiling as a preliminary check.")

    passed, rejected = [], Counter()
    source_outcomes, verified_outcomes = Counter(), Counter()
    pools = {}
    seen = set()
    with TemporaryDirectory(prefix="stage-games-") as tmp:
        scratch = Path(tmp) / "tello.json"
        for group in group_episodes(paths):
            first = group[0][1]
            source_outcomes.update(header["outcome"] for _, header in group)
            cfg = config_from_dict(first["manifest"]["config"])
            if not cfg.start.tello_stage or not cfg.world.flat_ground:
                rejected["outside flat Tello stage scenario"] += len(group)
                continue
            if (first["sim_version"], first["contract_version"]) != (SIM_VERSION, CONTRACT_VERSION):
                rejected["recorded simulator or contract version differs"] += len(group)
                continue
            episodes = []
            for path, _ in group:
                try:
                    episodes.append(Episode.read(path, cfg))
                except ValueError as exc:
                    print(f"Rejected {path}: {exc}")
                    rejected[str(exc)] += 1
            if not episodes:
                continue
            provenance = first["manifest"]
            pool_key = cfg.pool, cfg.clock.dt, provenance["requested_deck_rho"]
            if pool_key not in pools:
                pools[pool_key] = DeckPool.load(
                    args.device,
                    checkpoint=args.aero_checkpoint,
                    bank=args.bank,
                    rho=pool_key[-1],
                    dt=cfg.clock.dt,
                    cfg=cfg.pool,
                )
            try:
                values, results = replay(episodes, args, cfg, pools[pool_key])
            except ValueError as exc:
                print(f"Rejected {episodes[0].path.parent}: {exc}")
                rejected[str(exc)] += len(episodes)
                continue

            for index, episode in enumerate(episodes):
                if episode.name in seen:
                    raise ValueError(f"duplicate episode identity {episode.name}; use separate exports")
                seen.add(episode.name)
                samples = {key: value[: episode.end + 1, index] for key, value in values.items()}
                try:
                    check_replay(episode, samples, *(results[key][index] for key in ("outcome", "reason", "end")))
                except ValueError as exc:
                    print(f"Rejected {episode.name}: {exc}")
                    rejected[str(exc).split(" at tick ")[0]] += 1
                    continue
                verified_outcomes[episode.header["outcome"]] += 1
                candidate, issues = prepare(episode, samples, cfg, scratch, load_trajectory, setup)
                if issues:
                    rejected.update(issues)
                else:
                    candidate.header["replay_batch_width"] = results["batch_width"]
                    passed.append(candidate)

        selected = select_games(passed, args.count)
        if len(selected) >= MIN_GAMES:
            args.out.mkdir(parents=True, exist_ok=True)
            if any(args.out.glob("*/game.json")):
                raise ValueError("output already has a game set; choose a new --out")

            with TemporaryDirectory(prefix=".stage-games-", dir=args.out) as pending:
                pending = Path(pending)
                for game in selected:
                    write_game(pending / game.name, game)
                write_replay(args.replay, selected)
                for game in selected:
                    (pending / game.name).replace(args.out / game.name)
        else:
            print(f"At least {MIN_GAMES} passing games are required to publish a set.")
            selected = []

    print(
        f"Verified {sum(verified_outcomes.values())}/{len(paths)} bit-exact; {len(passed)} passed; {len(selected)} exported."
    )
    print(f"Source outcomes: {dict(source_outcomes)}")
    print(f"Verified outcomes: {dict(verified_outcomes)}")
    print(f"Rejected by reason (can overlap): {dict(sorted(rejected.items()))}")
    for game in selected:
        h, events = game.header, game.events
        print(
            f"{game.name} {h['selection']}, {h['outcome']} {h['outcome_s']:.2f}s, "
            f"stage end {h['stage_end_s']:.2f}s, stage separation {h['stage_min_separation_m']:.3f}m, "
            f"game closest {events['closest_approach']['center_distance_room_m']:.3f}m room, "
            f"wing turn {h['fixedwing_stage_turn_deg']:.1f}deg"
        )
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recorded", nargs="+", type=Path, help="native Parquet episode or run directories")
    mode.add_argument("--n", type=int, help="number of fresh stage episodes to record and replay")
    parser.add_argument("--config", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/stage-games"))
    parser.add_argument("--checkpoint", type=Path, help="league checkpoint for one side when recording with --n")
    parser.add_argument("--aero-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--bank", type=Path, default=SEA_LEVEL_BANK, help="truth bank used by a recorded run")
    parser.add_argument("--room", type=Path, default=TELLO / "room.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--count", type=int, choices=range(MIN_GAMES, MAX_GAMES + 1), default=8, help="Job AF requests 6–10 games"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--batch-size", type=int, help="original batch width if only part of its Parquet run is available"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--replay", type=Path, default=Path("sim/replays/stage_games.html"))
    args = parser.parse_args()
    if args.recorded and args.checkpoint:
        parser.error("--checkpoint is used with --n; replay of --recorded uses stored Goals")
    if args.n is not None and (args.n < 1 or args.bank != SEA_LEVEL_BANK or args.batch_size is not None):
        parser.error("--n needs a positive count and uses the default sea-level bank and its own batch width")
    torch.set_num_threads(2)  # Same CPU setting as the stage recorder.
    try:
        if args.n is not None:
            record(args)
        paths = sorted(
            {path.resolve() for root in args.recorded or [args.run_dir] for path in replay_viewer.find_episodes(root)}
        )
        if not paths:
            parser.error("no native Parquet episodes found")
        if args.n is not None and len(paths) != args.n:
            parser.error(f"recorded {len(paths)} complete episodes, expected {args.n}")
        count = export(paths, args)
        return 0 if count else 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
