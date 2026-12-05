"""Record complete GameEnv flights with scripted waypoints and native Parquet logging."""

import argparse
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from contracts.api import messages as msg
from fixedwing.api import DEFAULT_BANK, DEFAULT_CHECKPOINT, DEFAULT_TRUST, DeckPool
from sim.api import GameEnv, SimConfig
from sim.env import load_terrain
from sim.world.atmosphere import isa_rho

ROOT = Path(__file__).resolve().parents[2]


def route_altitude(env, views):
    """Keep the configured start clearance above the sampled approach."""
    wing = views["fixedwing"]
    start = wing["self"][:, :3]
    terrain = env.terrain
    if not hasattr(terrain, "cell_m"):
        return start[:, 2:3]
    # Sample the initial line at intervals no wider than a source DEM cell.
    intervals = math.ceil(env.cfg.start.range_max_m / terrain.cell_m)
    progress = torch.linspace(0, 1, intervals + 1, device=start.device, dtype=start.dtype)
    route = torch.lerp(start[:, None, :2], wing["marker"][:, None, :2], progress[None, :, None])
    return terrain.height(route).amax(dim=1, keepdim=True) + env.cfg.start.height_agl_m


@torch.no_grad()
def record(args):
    started = perf_counter()
    cfg = SimConfig()
    terrain_path = Path("sim/terrain") / f"{args.terrain}.pt"
    if args.terrain != "flat" and not (ROOT / terrain_path).is_file():
        raise FileNotFoundError(terrain_path)
    cfg = replace(
        cfg,
        world=replace(cfg.world, terrain_path=str(terrain_path), flat_ground=args.terrain == "flat"),
        pool=replace(cfg.pool, allow_surrogate_decks=args.fallback_bank),
    )
    terrain = load_terrain(cfg, args.device)
    bank = None if args.fallback_bank else args.bank
    source = "the portable surrogate proposal" if args.fallback_bank else "the terrain's truth bank"
    print(f"Loading {terrain.name} decks from {source}", flush=True)
    pool = DeckPool.load(
        args.device,
        checkpoint=args.checkpoint,
        trust_region=args.trust_region,
        bank=bank,
        rho=isa_rho(terrain.datum_m),
        dt=cfg.clock.dt,
        cfg=cfg.pool,
    )
    env = GameEnv(
        cfg,
        args.n,
        args.device,
        args.seed,
        pool=pool,
        terrain=terrain,
        auto_reset=False,
        log_mask=[True] * args.n,
        log_dir=args.out,
    )
    print(f"Recording {args.n} episodes with {len(pool.bank)} gated designs", flush=True)
    try:
        views = env.reset()
        marker = views["fixedwing"]["marker"]
        altitude = route_altitude(env, views)
        wing_velocity = torch.zeros_like(marker)
        # The quad follows an independent waypoint at its starting estimated height.
        quad_waypoint = torch.cat((marker[:, :2], views["quad"]["self"][:, 2:3]), dim=-1)
        steps = math.ceil(env.timeout_tick / cfg.clock.ticks_per_step)
        for _ in range(steps):
            wing = views["fixedwing"]
            ground = wing["self"][:, 2:3] - wing["agl"][:, None]
            height = torch.maximum(altitude, ground + cfg.start.height_agl_m)
            wing_goal = torch.cat((marker[:, :2], height, wing_velocity), dim=-1)
            estimate = views["quad"]["self"][:, :3]
            velocity = (quad_waypoint - estimate) / cfg.clock.brain_dt
            # GameEnv applies goal_guard exactly once and logs both raw and guarded Goals.
            quad_goal = torch.cat((quad_waypoint, velocity), dim=-1)
            views, _, done, info = env.step(wing_goal, quad_goal)
            if done.all().item():
                break
        else:
            raise RuntimeError("GameEnv did not finish all lanes by its timeout")
    finally:
        env.close()

    for lane, (outcome, reason, tick) in enumerate(
        zip(
            info["outcome"].tolist(),
            info["reason"].tolist(),
            info["tick"].tolist(),
            strict=True,
        )
    ):
        print(
            f"{terrain.name} {lane}-0 {msg.OUTCOME_NAMES[outcome]} / {msg.REASON_NAMES[reason]} / "
            f"{tick * cfg.clock.dt:.2f} s"
        )
    print(f"Wrote {args.out / 'episodes'} in {perf_counter() - started:.2f} wall s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--terrain", choices=("blue_mountains", "flat"), default="blue_mountains")
    parser.add_argument("--n", type=int, help="episode count, default 4 for Blue Mountains and 1 for flat")
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads, matching sim.bench")
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--fallback-bank", action="store_true", help="use the portable surrogate proposal")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=DEFAULT_TRUST)
    args = parser.parse_args()
    if args.n is None:
        args.n = 1 if args.terrain == "flat" else 4
    if args.n < 1 or args.threads < 1:
        parser.error("--n and --threads must be positive")
    torch.set_num_threads(args.threads)
    record(args)


if __name__ == "__main__":
    main()
