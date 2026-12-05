"""Fly matched starts against a parked quad or with both teachers."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from contracts.api import messages as msg
from fixedwing.api import DEFAULT_CHECKPOINT, MODEL_EXIT_NAMES
from policy.api import FixedWingTeacher, QuadTeacher, observe
from train.league.common import append_json, episode_columns, summarize
from train.pilot.site import MAPS
from train.sanity.common import load_pool, make_env, max_steps, parked_goal


def statistics(env, columns, closest, at_closest, min_agl, start_agl, exit_axes, design_ids):
    result = summarize(columns)
    reached = columns[:, msg.REACHED].bool()
    reaches = columns[reached, -2]
    result["reach_time_s"] = (None if not reaches.numel() else {
        "min": float(reaches.min()), "median": float(reaches.median()), "max": float(reaches.max()),
    })
    result["reach_rate"] = int(reached.sum()) / len(columns)
    result["quad_nogo_rate"] = result["events"]["quad_nogo"] / len(columns)
    result["designs_flown"] = int(design_ids.unique().numel())
    result["timeout_s"] = env.timeout_tick * env.cfg.clock.dt
    result["misses"] = []
    for lane in torch.where(~reached)[0].tolist():
        outcome = int(columns[lane, :len(msg.OUTCOME_NAMES)].argmax())
        axes = zip(MODEL_EXIT_NAMES, exit_axes[lane].tolist(), strict=True)
        result["misses"].append({
            "lane": lane,
            "design": int(design_ids[lane]),
            "outcome": msg.OUTCOME_NAMES[outcome],
            "closest_m": float(closest[lane]),
            "closest_s": float(at_closest[lane]),
            "end_s": float(columns[lane, -2]),
            "start_agl_m": float(start_agl[lane]),
            "min_agl_m": float(min_agl[lane]),
            "exit_axes": [name for name, hit in axes if hit],
        })
    result["miss_outcomes"] = dict(Counter(row["outcome"] for row in result["misses"]))
    return result


@torch.no_grad()
def evaluate(env, fixedwing, quad=None, *, sample=False, designs=None):
    if designs is None:
        designs = env.pool.bank[torch.arange(env.n, device=env.device) % len(env.pool.bank)]
    views = env.reset(designs=designs)
    marker = views["fixedwing"]["marker"][:, :2]
    closest = (views["fixedwing"]["self"][:, :2] - marker).norm(dim=-1)
    at_closest = torch.zeros_like(closest)
    start_agl = views["fixedwing"]["agl"].clone()
    min_agl = start_agl.clone()
    memory = quad_memory = None
    columns = torch.zeros_like(episode_columns(env, env.info))
    poll = env.cfg.clock.hz // env.cfg.clock.ticks_per_step
    for step in range(max_steps(env)):
        distribution, _, memory = fixedwing.act(observe(views, "fixedwing"), memory)
        goal = distribution.goal(distribution.sample() if sample else distribution.mode())
        if quad is None:
            quad_goal = parked_goal(views)
        else:
            quad_dist, _, quad_memory = quad.act(observe(views, "quad"), quad_memory)
            quad_goal = quad_dist.goal(quad_dist.mode())
        views, _, done, info = env.step(goal, quad_goal, shaping_scale=0.0)
        columns = torch.where((done & (columns[:, -2] == 0))[:, None], episode_columns(env, info), columns)
        truth = info["truth"]["fw"]
        distance = (truth["pos"][:, :2] - marker).norm(dim=-1)
        at_closest = torch.where(distance < closest, info["time_s"], at_closest)
        closest = closest.minimum(distance)
        min_agl = min_agl.minimum(truth["agl"])
        if (step + 1) % poll == 0 and bool(done.all()):
            break
    return statistics(env, columns, closest, at_closest, min_agl, start_agl, truth["model_exit_axes"], designs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", action="append", choices=MAPS)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, help="per map; default flies every gated design once")
    parser.add_argument("--record", type=int, default=0, help="record this many leading lanes per map")
    parser.add_argument("--opposed", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes is not None and args.episodes < 1 or args.record < 0:
        parser.error("expected a positive episode count and a nonnegative record count")
    torch.set_num_threads(2)  # Simulator benchmark CPU setting.
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.map or MAPS:
        started = perf_counter()
        pool = load_pool(name, args.device, args.checkpoint)
        n = len(pool.bank) if args.episodes is None else args.episodes
        log_mask = torch.arange(n, device=pool.device) < args.record if args.record else None
        env = make_env(name, pool, n, args.seed, opposed=args.opposed, config=args.config, auto_reset=False,
                       log_mask=log_mask, log_dir=args.out / "recorded" / name)
        try:
            row = evaluate(env, FixedWingTeacher(), QuadTeacher() if args.opposed else None)
        finally:
            env.close()
        row.update(map=name, seed=args.seed, opposed=args.opposed, bank_sha256=pool.bank_hash,
                   gated_designs=len(pool.bank), wall_s=perf_counter() - started)
        append_json(args.out / "episodes.jsonl", row)
        print(json.dumps({key: value for key, value in row.items() if key != "misses"}), flush=True)


if __name__ == "__main__":
    main()
