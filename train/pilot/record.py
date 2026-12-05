"""Record deterministic residual pilot flights through GameEnv's Parquet logger."""

import argparse
import math
from dataclasses import replace
from pathlib import Path

import torch

from contracts.api import messages as msg
from sim.api import GameEnv

from .courses import DEFAULT_LAP_S, REFERENCE_S, rotate
from .model import load_pilot
from .site import MAPS, config_for_map, load_pool


@torch.no_grad()
def record(args):
    cfg = config_for_map(args.terrain)
    cfg = replace(cfg, rules=replace(cfg.rules, terminate_reached=False, terminate_tagged=False, timeout_s=REFERENCE_S))
    pilot = load_pilot(args.checkpoint, cfg, args.device)
    pool = load_pool(args.terrain, args.device, bank=args.bank)
    courses = ("line", "turn", "marker")
    env = GameEnv(cfg, len(courses), args.device, args.seed, pool=pool, pilot=pilot, auto_reset=False,
                  log_mask=[True] * len(courses), log_dir=args.out)
    if env.terrain.name != args.terrain:
        env.close()
        raise ValueError(f"expected {args.terrain}, found {env.terrain.name}")
    try:
        views = env.reset()
        wing = views["fixedwing"]
        pos = wing["self"][:, msg.TRACK_POS].clone()
        vel = wing["self"][:, msg.TRACK_VEL]
        heading = torch.atan2(vel[:, 0], vel[:, 1])
        speed = vel[:, :2].norm(dim=-1)
        quad_pos = views["quad"]["self"][:, msg.TRACK_POS]
        quad_goal = torch.cat((quad_pos, torch.zeros_like(quad_pos)), dim=-1)
        zero = torch.zeros_like(speed)
        marker = wing["marker"].clone()
        marker[:, 2] = env.terrain.height(marker[:, :2]) + cfg.start.height_agl_m
        # Use the initial GameEnv headings and airspeeds as the references
        # for straight and turning Goal streams.
        for t in range(math.ceil(env.timeout_tick / cfg.clock.ticks_per_step)):
            elapsed = t * cfg.clock.brain_dt
            rate = math.tau / DEFAULT_LAP_S
            angle = rate * elapsed
            east = zero.clone()
            north = speed * elapsed
            ve, vn = zero.clone(), speed.clone()
            east[1], north[1] = speed[1] * (1 - math.cos(angle)) / rate, speed[1] * math.sin(angle) / rate
            ve[1], vn[1] = speed[1] * math.sin(angle), speed[1] * math.cos(angle)
            goal_pos = pos.clone()
            goal_pos[:, :2] += rotate(east, north, heading)
            goal_vel = torch.cat((rotate(ve, vn, heading), zero[:, None]), dim=-1)
            goal_pos[-1], goal_vel[-1] = marker[-1], 0.0
            _, _, done, info = env.step(torch.cat((goal_pos, goal_vel), dim=-1), quad_goal, shaping_scale=0.0)
            if bool(done.all()):
                break
    finally:
        env.close()
    for kind, outcome, reason, ticks in zip(
        courses, info["outcome"].tolist(), info["reason"].tolist(), info["tick"].tolist(), strict=True
    ):
        print(f"{args.terrain}/{kind}: {msg.OUTCOME_NAMES[outcome]}, {msg.REASON_NAMES[reason]}, {ticks * cfg.clock.dt:g}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--terrain", choices=MAPS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2, help="same CPU settings as sim.bench")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    record(args)


if __name__ == "__main__":
    main()
