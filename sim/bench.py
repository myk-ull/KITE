"""Measure simulation throughput and run a scripted two-vehicle flight."""

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from contracts.api import QUAD_GOAL_SPEED_MPS
from contracts.api import messages as msg
from fixedwing.api import DEFAULT_BANK, DEFAULT_CHECKPOINT, DEFAULT_TRUST, DeckPool
from quadcopter.api import FittedQuad, QuadConfig

from .config import SimConfig, load_config
from .env import GameEnv, load_terrain
from .world.atmosphere import isa_rho


def constant_goals(env, views):
    fw = views["fixedwing"]["self"]
    quad = views["quad"]["self"]
    marker = views["fixedwing"]["marker"].clone()
    # The approach uses the marker's horizontal coordinates at the starting altitude.
    marker[:, 2] = fw[:, 2]
    fw_goal = torch.cat((marker, torch.zeros_like(marker)), -1)
    toward = fw[:, :3] - quad[:, :3]
    toward[:, 2] = 0
    speed = toward.norm(dim=-1, keepdim=True)
    pursue = toward / torch.where(speed > 0, speed, 1.0) * QUAD_GOAL_SPEED_MPS
    return fw_goal, torch.cat((fw[:, :3], pursue), -1)


def _demo(cfg, device, args, pool, terrain):
    n = args.n[0]
    env = GameEnv(
        cfg,
        n,
        device,
        args.seed,
        pool=pool,
        quad=FittedQuad(QuadConfig(), n, device) if args.fitted_quad else None,
        terrain=terrain,
        auto_reset=False,
        compile_physics=args.compile_physics,
        log_mask=None if args.log_dir is None else [True] * n,
        log_dir=args.log_dir,
    )
    views = env.reset()
    fw, quad = constant_goals(env, views)
    # Each lane either terminates early or reaches the §8.4 timeout.
    steps = (env.timeout_tick + cfg.clock.ticks_per_step - 1) // cfg.clock.ticks_per_step
    for _ in range(steps):
        _, _, done, info = env.step(fw, quad)
        if done.all().item():
            break
    env.close()
    for lane, (outcome, reason, tick) in enumerate(
        zip(info["outcome"].tolist(), info["reason"].tolist(), info["tick"].tolist(), strict=True)
    ):
        print(
            f"env={lane} outcome={msg.OUTCOME_NAMES[outcome]} reason={msg.REASON_NAMES[reason]} "
            f"tick={tick} t={tick * cfg.clock.dt:.2f}s"
        )
    if args.log_dir is not None:
        print(f"logs={args.log_dir / 'episodes'}")


def _measure(cfg, device, args, pool, terrain):
    is_cuda = device.type == "cuda"
    if is_cuda:
        print(torch.cuda.get_device_name(device), flush=True)
        synchronize = partial(torch.cuda.synchronize, device)
    elif device.type == "mps":
        print("Apple Metal (MPS)", flush=True)
        synchronize = torch.mps.synchronize
    else:
        print(f"CPU, PyTorch threads={torch.get_num_threads()}", flush=True)
        synchronize = None
    for n in args.n:
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        env = GameEnv(
            cfg, n, device, args.seed, pool=pool, terrain=terrain, auto_reset=not args.no_auto_reset,
            quad=FittedQuad(QuadConfig(), n, device) if args.fitted_quad else None,
            compile_physics=args.compile_physics,
        )
        views = env.reset()
        fw, quad = constant_goals(env, views)
        for _ in range(args.warmup):
            env.step(fw, quad)
        if synchronize is not None:
            synchronize()
        started = perf_counter()
        advanced_ticks = torch.zeros_like(env.state.tick)
        for _ in range(args.steps):
            before = env.state.tick
            _, _, _, info = env.step(fw, quad)
            advanced_ticks += info["tick"] - before
        if synchronize is not None:
            synchronize()
        seconds = perf_counter() - started
        rate = n * args.steps / seconds
        simulated = advanced_ticks.sum().item() * cfg.clock.dt / seconds
        peak = f" peak_allocated_MiB={torch.cuda.max_memory_allocated(device) / 2**20:.1f}" if is_cuda else ""
        print(
            f"N={n:>6} env_steps/s={rate:>11,.1f} simulated_s/wall_s={simulated:>10,.1f} wall_s={seconds:.3f}{peak}",
            flush=True,
        )
        del env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n", type=int, nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=12, help="timed 10 Hz steps")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU threads")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=DEFAULT_TRUST)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--fallback-bank", action="store_true", help="benchmark the portable single-design proposal")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--demo", action="store_true", help="fly one episode per lane and print the outcome")
    parser.add_argument("--log-dir", type=Path, help="write demo episode data below this run directory")
    parser.add_argument("--no-auto-reset", action="store_true", help="time physics without assignment on reset")
    parser.add_argument("--fitted-quad", action="store_true", help="benchmark the fitted quad and MLP #2")
    parser.add_argument("--compile-physics", action="store_true", help="compile the fixed-wing physics tick on CUDA")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.n = args.n or ([3] if args.demo else ([2, 8, 32] if device.type == "cpu" else [1024, 4096, 16384]))
    if min(*args.n, args.steps, args.threads) < 1 or args.warmup < 0:
        parser.error("batch sizes, steps, CPU threads, and warmup must be valid")
    torch.set_num_threads(args.threads)
    cfg = SimConfig() if args.config is None else load_config(args.config)
    if args.flat:
        cfg = replace(cfg, world=replace(cfg.world, flat_ground=True))
    terrain = load_terrain(cfg, device)
    pool = DeckPool.load(
        device,
        checkpoint=args.checkpoint,
        trust_region=args.trust_region,
        bank=None if args.fallback_bank else args.bank,
        rho=isa_rho(terrain.datum_m),
        dt=cfg.clock.dt,
        cfg=cfg.pool,
    )
    print(f"terrain={terrain.name} datum_m={terrain.datum_m:.2f} bank_designs={len(pool.bank)}", flush=True)
    run = _demo if args.demo else _measure
    run(cfg, device, args, pool, terrain)


if __name__ == "__main__":
    main()
