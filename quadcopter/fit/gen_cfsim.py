"""Generate the offline MLP #2 cfsim dataset, or replay supplied takeoff-frame targets.

Run with the cfsim venv and the repo plus external/cfsim on PYTHONPATH. Set
PYTHONDONTWRITEBYTECODE=1 and NUMBA_CACHE_DIR outside external/cfsim to keep it read-only.

Arrays are time-major (T, N, ...) except t (T,) and episode fields (N, ...).
At t[k], log and truth precede action[k]; status is the result of that action.
valid includes the terminal command and excludes the frozen tail. Replay accepts
target (T, N, 6) and optional params, param_names, batch_seed, seed, start_pos,
start_vel, p0 and psi0 from this format. A generated shard can be replayed whole.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from cfsim import state as st
from cfsim.core import init_state
from cfsim.deploy import sanitize_actions
from cfsim.env import CFEnv
from cfsim.params import PARAM_NAMES, PARAM_SOURCE
from cfsim.track_task import MAX_TARGET_SPEED, PathGen, clip_volume
from runtime.mlp import MLPPolicy, file_sha256

from contracts.frames import RoomConfig, game_goal_to_room, room_goal_to_game, room_to_game
from contracts.guard import BRAIN_DT_S, PHYSICS_DT_S, extrapolate, goal_guard


ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = ROOT / "external/cfsim/models/track/student.npz"
DEFAULT_OUT = ROOT / "runs/quad/cfsim"
ROOM = RoomConfig()  # docs/plan-sim.md §8.2: game target box and height band.
Z_RANGE = (ROOM.min_z_m, ROOM.max_z_m)
CMD_HZ = round(1 / PHYSICS_DT_S)  # docs/plan-sim.md §5: MLP #2 command clock.
BRAIN_TICKS = round(BRAIN_DT_S * CMD_HZ)  # docs/plan-sim.md §5: 10 Hz Goals.
EPISODE_S = 20  # J2 brief: synchronous 20 s rollouts.
SPEED_RANGE = (0.1, MAX_TARGET_SPEED)  # cfsim plan-track.md D2 and docs/plan-sim.md §7.4.
STEP_HALF_WIDTH_M = 0.8  # J2 brief: per-axis takeoff-relative point-target range.
STEP_HOLD_S = (2, 4)  # J2 brief: point-target switching interval.
MEASURED_K = (1.24, 1.57, 2.25)  # docs/plan-quad.md §1.12, landing-ratio estimates.
GRID_K = sorted((*MEASURED_K, *(0.5 * (a + b) for a, b in zip(MEASURED_K, MEASURED_K[1:]))))
STREAM_TYPES = ("paths", "goal_walk", "steps")
PATH_TYPES = ("line", "circle8", "wander")  # cfsim.track_task.PathGen, plan-track.md D1.
TRUTH_FIELDS = {"truth_pos": "pos", "truth_vel": "vel", "truth_rpy": "rpy", "truth_omega": "omega"}
ENV_SETTINGS = dict(
    firmware="2026.08", drones_on_dongle=2, drones_per_world=1,  # MLP #2 training, plan-quad §3.
    randomize=True, cmd_hz=CMD_HZ, spawn="air", spawn_yaw="0", auto_reset=False,  # J2 brief.
)


@dataclass(frozen=True)
class SamplingConfig:
    grid_fraction: float = 0.25  # OPEN: minority share of forced Flow-deck scales (J2).
    goal_resample_probability: float = 0.15  # OPEN: per 10 Hz tick, draw a new velocity.
    goal_reverse_probability: float = 0.10  # OPEN: per 10 Hz tick, flip the current velocity.


SAMPLING = SamplingConfig()


def episode_rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(stream,)))


def reset_air(env, batch_seed, replay):
    """CFEnv samples the world, parameters and noise. Rebuild its hover state at J2's start height."""
    env.reset()
    if "params" in replay:
        env.P[:] = replay["params"]
    params = env.params
    rng = episode_rng(batch_seed, 0)
    # Sample x/y in the game box and z in its height band (plan-sim §8.2).
    spawn = np.column_stack((rng.uniform(-ROOM.half_width_m, ROOM.half_width_m, (env.n, 2)),
                             rng.uniform(*Z_RANGE, env.n)))
    start_pos = replay.get("start_pos", spawn)
    start_vel = replay.get("start_vel", np.zeros_like(start_pos))
    p0 = replay.get("p0", np.column_stack((start_pos[:, :2], params.z_rest)))
    if "p0" in replay and "start_pos" not in replay:
        start_pos[:, :2] = p0[:, :2]
    psi0 = replay.get("psi0", np.zeros(env.n))
    rpy = np.column_stack((np.zeros((env.n, 2)), psi0))
    # Mirror cfsim.env.CFEnv._reset for an air spawn with a held hover command.
    env.S[:] = init_state(
        env.P, start_pos, vel=start_vel, rpy=rpy, motor_thrust=(params.mass * params.g / 4.0)[:, None],
        landed=np.zeros(env.n, dtype=bool), sp_thrust=np.floor(params.hover_thrust_u16()),
        p0=p0, psi0=psi0, flags=env.flags,
    )
    env.obs = st.view(env.S, "obs").copy()
    return start_pos, start_vel, p0, psi0


def point_steps(rng, ticks, p0, lo, hi):
    low_xy = np.maximum(lo[:2], p0[:2] - STEP_HALF_WIDTH_M)
    high_xy = np.minimum(hi[:2], p0[:2] + STEP_HALF_WIDTH_M)
    target = np.zeros((ticks, 6), dtype=np.float32)
    k = 0
    while k < ticks:
        end = k + rng.integers(STEP_HOLD_S[0] * CMD_HZ, STEP_HOLD_S[1] * CMD_HZ + 1)
        target[k:end, :2] = rng.uniform(low_xy, high_xy) - p0[:2]
        target[k:end, 2] = rng.uniform(*Z_RANGE) - p0[2]
        k = end
    return target


def goal_velocities(rng, brain_steps):
    direction = rng.normal(size=(brain_steps, 3))
    speed = rng.uniform(*SPEED_RANGE, size=(brain_steps, 1))
    velocity = direction * (speed / np.linalg.norm(direction, axis=1, keepdims=True))
    event = rng.random(brain_steps)
    for k in range(1, brain_steps):
        if event[k] < SAMPLING.goal_reverse_probability:
            velocity[k] = -velocity[k - 1]
        elif event[k] >= SAMPLING.goal_reverse_probability + SAMPLING.goal_resample_probability:
            velocity[k] = velocity[k - 1]
    return velocity


def make_targets(env, ticks, seeds, batch_seed, start_pos, p0):
    mix_rng = episode_rng(batch_seed, 1)
    streams = np.resize(STREAM_TYPES, env.n)
    mix_rng.shuffle(streams)
    path_rows = np.flatnonzero(streams == "paths")
    assigned_paths = np.resize(PATH_TYPES, path_rows.size)
    mix_rng.shuffle(assigned_paths)
    path_type = np.full(env.n, "", dtype=assigned_paths.dtype)
    path_type[path_rows] = assigned_paths
    lo, hi = clip_volume(env.room_arr, z_range=Z_RANGE)  # cfsim training's horizontal inset.
    targets = np.empty((ticks, env.n, 6), dtype=np.float32)
    walk_rows = np.flatnonzero(streams == "goal_walk")
    brain_steps = (ticks + BRAIN_TICKS - 1) // BRAIN_TICKS
    goals = torch.zeros((brain_steps, walk_rows.size, 6), dtype=torch.float32)

    for i in path_rows:
        rng = episode_rng(seeds[i], 2)
        gen = PathGen(rng, lo, hi, v_range=SPEED_RANGE, horizon_s=ticks / CMD_HZ, hz=CMD_HZ)
        hold = rng.uniform(0.5, 1.5)  # cfsim.track_task.TrackTask air-spawn hover hold, plan-track.md D1.
        timeline, _, _ = getattr(gen, path_type[i])(start_pos[i], hold)
        path = timeline.sample(gen.times[:ticks])
        path[:, :3] -= p0[i]  # Generation uses heading 0, so only the origin changes.
        targets[:, i] = path
    for i in np.flatnonzero(streams == "steps"):
        targets[:, i] = point_steps(episode_rng(seeds[i], 2), ticks, p0[i], lo, hi)
    for j, i in enumerate(walk_rows):
        goals[:, j, 3:] = torch.from_numpy(goal_velocities(episode_rng(seeds[i], 2), brain_steps))
    return targets, streams, path_type, walk_rows, room_goal_to_game(goals)


def rollout(policy, batch_seed, seeds, ticks, *, scale_source="prior", replay=None, extras="default"):
    n = seeds.size
    overriding = {}
    if scale_source == "grid":
        scales = np.resize(1.0 / np.asarray(GRID_K) - 1.0, n)
        episode_rng(batch_seed, 3).shuffle(scales)
        overriding["est_vel_scale"] = scales  # cfsim.params.apply_overrides accepts a value per row.
    env = CFEnv(n, seed=batch_seed, extras=extras, max_time_s=ticks / CMD_HZ,
                param_overrides=overriding, **ENV_SETTINGS)
    start_pos, start_vel, p0, psi0 = reset_air(env, batch_seed, {} if replay is None else replay)
    if replay is None:
        target, streams, path_type, walk_rows, goals = make_targets(env, ticks, seeds, batch_seed, start_pos, p0)
        target_input = target
        scale_labels = np.full(n, scale_source)
    else:
        target_input = replay["target"]
        target = target_input.astype(np.float32, copy=False)
        streams = replay.get("stream_type", np.full(n, "replay"))
        path_type = replay.get("path_type", np.full(n, ""))
        walk_rows = np.empty(0, dtype=np.intp)
        scale_labels = replay.get("scale_source", np.full(n, "params" if "params" in replay else "prior"))

    data = {
        "t": np.arange(ticks, dtype=np.float32) / CMD_HZ,
        "target": target, "action": np.empty((ticks, n, 4), np.float32),
        "log": np.empty((ticks, n, st.NOBS), np.float32),
        "status": np.empty((ticks, n), np.float32), "valid": np.empty((ticks, n), bool),
        "stream_type": streams, "path_type": path_type, "scale_source": scale_labels,
        "params": env.P.copy(), "param_names": np.array(PARAM_NAMES),
        "est_vel_scale": env.params.est_vel_scale.copy(),
        "start_pos": start_pos, "start_vel": start_vel, "p0": p0, "psi0": psi0,
        "seed": seeds, "batch_seed": np.uint64(batch_seed),
    }
    data.update({key: np.empty((ticks, n, 3), np.float32) for key in TRUTH_FIELDS})

    policy.reset()
    log, truth = env.obs, env.truth()
    walk_origins = p0[walk_rows]
    for k in range(ticks):
        active = ~env.finished
        if walk_rows.size:
            if k % BRAIN_TICKS == 0:
                estimate_room = log[walk_rows, :3] + walk_origins
                estimate_game = room_to_game(torch.from_numpy(estimate_room.astype(np.float32)))
                guarded = goal_guard(goals[k // BRAIN_TICKS], estimate_game, room=ROOM)
            target[k, walk_rows] = game_goal_to_room(guarded).numpy()
            target[k, walk_rows, :3] -= walk_origins
            guarded = extrapolate(guarded, room=ROOM)

        data["log"][k] = log
        for key, field in TRUTH_FIELDS.items():
            data[key][k] = truth[field]
        policy_action = policy.act(log, target_input[k])
        policy_action[~active] = np.nan
        action = sanitize_actions(policy_action, env.action_check)
        data["action"][k] = action
        data["valid"][k] = active
        log, _, _, _, info = env.step(action)
        truth = info["truth"]
        data["status"][k] = info["status"]

    data["valid_steps"] = data["valid"].sum(axis=0)
    data["final_log"] = log.astype(np.float32)
    for key, field in TRUTH_FIELDS.items():
        data[f"final_{key}"] = truth[field].astype(np.float32)
    return data


def read_replay(path):
    with np.load(path, allow_pickle=False) as source:
        key = "target" if "target" in source else "targets"
        if key not in source:
            raise ValueError("replay needs target (T, N, 6)")
        target = source[key]
        if (target.ndim != 3 or target.shape[2] != 6 or not all(target.shape[:2])
                or target.dtype.kind not in "fiu" or not np.isfinite(target).all()):
            raise ValueError("replay target must be a finite, nonempty (T, N, 6) numeric array")
        data = {"target": target}
        n = target.shape[1]
        for name, shape in {"start_pos": (n, 3), "start_vel": (n, 3), "p0": (n, 3), "psi0": (n,)}.items():
            if name in source:
                row = np.asarray(source[name], dtype=np.float64)
                if row.shape != shape or not np.isfinite(row).all():
                    raise ValueError(f"replay {name} must be finite with shape {shape}")
                data[name] = row
        if "params" in source:
            params = np.asarray(source["params"], dtype=np.float64)
            if params.shape != (n, len(PARAM_NAMES)) or not np.isfinite(params).all():
                raise ValueError(f"replay params must be finite with shape ({n}, {len(PARAM_NAMES)})")
            if "param_names" in source:
                names = source["param_names"].astype(str).tolist()
                if len(names) != len(PARAM_NAMES) or set(names) != set(PARAM_NAMES):
                    raise ValueError("replay param_names must contain every cfsim parameter name once")
                params = params[:, [names.index(name) for name in PARAM_NAMES]]
            data["params"] = params
        for name, shape in {"batch_seed": (), "seed": (n,)}.items():
            if name in source:
                value = source[name]
                if value.shape != shape or value.dtype.kind not in "iu" or np.any(value < 0):
                    raise ValueError(f"replay {name} must be a nonnegative integer array with shape {shape}")
                data[name] = value.astype(np.uint64)
        for name in ("stream_type", "path_type", "scale_source"):
            if name in source:
                if source[name].shape != (n,):
                    raise ValueError(f"replay {name} must have shape ({n},)")
                data[name] = source[name].astype(str)
    return data


def counts(values):
    labels, totals = np.unique(values, return_counts=True)
    return {str(label): int(count) for label, count in zip(labels, totals)}


def write_shard(out, name, data, provenance):
    dest = out / name
    temporary = dest.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **data, **provenance)
    temporary.replace(dest)
    valid_steps = data["valid_steps"]
    terminals = data["status"][valid_steps - 1, np.arange(valid_steps.size)].astype(int)
    summary = {
        "file": name, "batch_seed": int(data["batch_seed"]),
        "episodes": int(valid_steps.size), "row_slots": int(data["valid"].size),
        "valid_steps": int(valid_steps.sum()), "stream_episodes": counts(data["stream_type"]),
        "final_status": counts(np.asarray(st.STATUS_NAMES)[terminals]), "bytes": dest.stat().st_size,
    }
    print(f"{name}: {summary['episodes']} episodes, {summary['valid_steps']:,} live steps, "
          f"streams {summary['stream_episodes']}, final status {summary['final_status']}", flush=True)
    return summary


def summarize_split(shards, first_seed, last_seed):
    streams = {kind: sum(s["stream_episodes"].get(kind, 0) for s in shards)
               for kind in sorted({kind for shard in shards for kind in shard["stream_episodes"]})}
    return {
        "episode_seed_range": [first_seed, last_seed],  # Half-open; individual seeds are in each shard.
        **{key: sum(shard[key] for shard in shards) for key in ("episodes", "row_slots", "valid_steps", "bytes")},
        "stream_episodes": streams, "shards": shards,
    }


def generate(args, policy, provenance):
    splits = {}
    next_seed = args.seed
    for split in ("fit", "val", "test"):
        n = getattr(args, f"{split}_episodes")
        first_seed = next_seed
        shards = []
        grid_n = round(n * SAMPLING.grid_fraction)
        for scale_source, episodes in (("prior", n - grid_n), ("grid", grid_n)):
            for offset in range(0, episodes, args.batch_episodes):
                size = min(args.batch_episodes, episodes - offset)
                seeds = np.arange(next_seed, next_seed + size, dtype=np.uint64)
                start = perf_counter()
                data = rollout(policy, next_seed, seeds, EPISODE_S * CMD_HZ, scale_source=scale_source)
                summary = write_shard(args.out, f"{split}-{len(shards):04d}.npz", data, provenance)
                summary["scale_source"] = scale_source
                summary["seconds"] = round(perf_counter() - start, 3)
                shards.append(summary)
                next_seed += size
                del data
        splits[split] = summarize_split(shards, first_seed, next_seed)
    return splits


def replay_file(args, policy, provenance):
    replay = read_replay(args.replay)
    ticks, n, _ = replay["target"].shape
    batch_seed = int(replay.get("batch_seed", args.seed))
    seeds = replay.get("seed", np.arange(batch_seed, batch_seed + n, dtype=np.uint64))
    data = rollout(policy, batch_seed, seeds, ticks, replay=replay, extras=args.extras)
    summary = write_shard(args.out, "replay-0000.npz", data, provenance)
    return {"replay": {"episode_seeds": seeds.tolist(), **summary}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="output directory (default: runs/quad/cfsim, or its replay subdir)")
    parser.add_argument("--seed", type=int, default=0, help="first episode seed, also the first CFEnv batch seed")
    # J2 brief requests a few million fit ticks and quarter-size holdouts at 2,000 ticks per episode.
    parser.add_argument("--fit-episodes", default=1536, type=int)
    parser.add_argument("--val-episodes", default=384, type=int)
    parser.add_argument("--test-episodes", default=384, type=int)
    parser.add_argument("--batch-episodes", default=384, type=int, help="episodes per generation shard")
    parser.add_argument("--replay", type=Path, help="npz of takeoff-frame targets to feed to MLP #2 at 100 Hz")
    parser.add_argument("--extras", choices=("default", "none"), default="default",
                        help="replay only: use 'none' for the deterministic comparison in plan-quad §6")
    args = parser.parse_args()
    n = args.fit_episodes + args.val_episodes + args.test_episodes
    if args.seed < 0 or args.seed + n > np.iinfo(np.uint64).max:
        parser.error("episode seeds must fit in uint64")
    if min(args.fit_episodes, args.val_episodes, args.test_episodes) < 0 or n == 0 or args.batch_episodes < 1:
        parser.error("provide nonnegative split sizes and positive total and batch sizes")
    if not args.replay and args.extras != "default":
        parser.error("--extras is available only with --replay")
    args.out = args.out or (DEFAULT_OUT / "replay" if args.replay else DEFAULT_OUT)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("*.npz")) or (args.out / "data_card.json").exists():
        parser.error(f"{args.out} already contains a dataset; choose a fresh --out directory")

    start = perf_counter()
    policy = MLPPolicy.load(MODEL_FILE)
    provenance = {"model_sha256": file_sha256(MODEL_FILE), "generator_sha256": file_sha256(__file__)}
    if args.replay:
        provenance["replay_sha256"] = file_sha256(args.replay)
        splits = replay_file(args, policy, provenance)
    else:
        splits = generate(args, policy, provenance)
    elapsed = perf_counter() - start
    card = {
        "schema_version": 1,
        "generator": "quadcopter.fit.gen_cfsim", "model": str(MODEL_FILE.relative_to(ROOT)),
        **provenance,
        "env": {**ENV_SETTINGS, "extras": args.extras, "physical_room": asdict(CFEnv(1).room)},
        "generation_episode_s": EPISODE_S if not args.replay else None,
        "generation_spawn_height_room_m": list(Z_RANGE), "generation_goal_room": asdict(ROOM),
        "replay_input": str(args.replay) if args.replay else None,
        "sampling_open": asdict(SAMPLING), "flow_k_grid": GRID_K,
        "flow_scale_grid": [1.0 / k - 1.0 for k in GRID_K],
        "flow_prior_source": PARAM_SOURCE["est_vel_scale"],
        "layout": "time-major (T,N,...); t is (T,); episode metadata is (N,...) unless scalar",
        "timing": "t, log, target and truth are pre-command; status is post-command. "
                  "valid includes the terminal command; action is NaN in the frozen tail. "
                  "final_log and final_truth_* are the endpoint of the final valid command.",
        "frames": "target/log use takeoff coordinates; truth_pos, truth_vel and truth_rpy use room coordinates; "
                  "truth_omega is in the body frame; truth angles and rates are radians and radians/s.",
        "action_fields": ["roll_deg", "pitch_deg", "yaw_rate_deg_s", "thrust_u16"],
        "log_fields": list(st.OBS_FIELDS), "status_names": list(st.STATUS_NAMES), "param_names": list(PARAM_NAMES),
        "seed_scheme": "Generation allocates consecutive disjoint episode seeds across fit/val/test. "
                       "Ranges are half-open. CFEnv uses the first episode seed as batch_seed; "
                       "stream RNGs derive from episode seeds; replay a whole shard to match batched drafts.",
        "splits": splits,
        "elapsed_s": round(elapsed, 3),
        "row_slots_per_s": round(sum(split["row_slots"] for split in splits.values()) / elapsed),
        "valid_steps_per_s": round(sum(split["valid_steps"] for split in splits.values()) / elapsed),
    }
    card_text = json.dumps(card, indent=2) + "\n"
    (args.out / "data_card.json").write_text(card_text)
    print(card_text, end="", flush=True)


if __name__ == "__main__":
    main()
