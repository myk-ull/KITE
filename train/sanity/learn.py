"""Train a fixed-wing GRU from initialization against a parked quad."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic

import torch

from fixedwing.api import DEFAULT_CHECKPOINT
from policy.api import BrainConfig, GRUBrain, observe, save
from sim.api import SIM_VERSION
from train.league.actor import LeaguePolicy, LeaguePPO, compact, stack_tokens
from train.league.common import append_json, atomic_json, episode_columns, split_bank, summarize
from train.pilot.site import MAPS
from train.ppo import PPOConfig, Rollout
from train.sanity.common import load_pool, make_env, parked_goal


class FlightBatch:
    def __init__(self, env):
        self.env = env
        self.views = env.reset()
        self.memory = None

    @torch.no_grad()
    def collect(self, brain, steps):
        initial_memory = self.memory
        tokens, actions, log_probs, values, rewards, terminals, results = ([] for _ in range(7))
        for _ in range(steps):
            observation = observe(self.views, "fixedwing")
            distribution, critic, self.memory = brain.act(observation, self.memory)
            action = distribution.sample()
            quad_goal = parked_goal(self.views)
            self.views, reward, done, info = self.env.step(distribution.goal(action), quad_goal, shaping_scale=1.0)
            tokens.append(compact(observation))
            actions.append(action)
            log_probs.append(distribution.log_prob(action))
            values.append(brain.value(critic))
            rewards.append(reward[:, 0])
            terminals.append(done)
            results.append(episode_columns(self.env, info))
        value = torch.stack(values)
        done = torch.stack(terminals)
        bootstrap = brain.value(observe(self.views, "fixedwing").critic)
        following = torch.cat((value[1:], bootstrap[None])).masked_fill(done, 0)
        inputs = stack_tokens(tokens)
        episodes = torch.stack(results)[done]
        return Rollout({"tokens": inputs}, {"goal": torch.stack(actions)}, torch.stack(log_probs),
                       value, torch.stack(rewards), following, done, inputs.episode_start, initial_memory), episodes


def train(args):
    if (args.out / "run.json").exists():
        raise FileExistsError(f"choose a fresh run directory, found {args.out / 'run.json'}")
    torch.set_num_threads(2)  # Simulator benchmark CPU setting.
    torch.manual_seed(args.seed)
    pool = load_pool(args.map, args.device, args.checkpoint)
    bank_artifact_hash = pool.bank_hash
    split_bank(pool, held_out=False)
    brain = GRUBrain("fixedwing").to(args.device)
    config = PPOConfig()
    optimizer = LeaguePPO(LeaguePolicy(brain), config)
    env = make_env(args.map, pool, args.lanes, args.seed, config=args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoints = args.out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    atomic_json(args.out / "run.json", {
        "map": args.map, "bank_sha256": pool.bank_hash, "bank_artifact_sha256": bank_artifact_hash,
        "training_designs": len(pool.bank), "seed": args.seed,
        "lanes": args.lanes, "steps": args.steps, "seconds": args.seconds, "snapshot_s": args.snapshot_s,
        "shaping_scale": 1.0, "brain": asdict(brain.cfg), "ppo": asdict(config), "sim": SIM_VERSION,
        "geometry": asdict(env.cfg.start),
    })
    batch = FlightBatch(env)
    save(checkpoints / "000000.pt", brain, sim_version=SIM_VERSION)
    update = 0
    started = monotonic()
    next_snapshot = args.snapshot_s
    try:
        while monotonic() - started < args.seconds or update == 0:
            batch_started = monotonic()
            rollout, episodes = batch.collect(brain, args.steps)
            optimizer_stats = {key: float(value) for key, value in optimizer.update(rollout).items()}
            update += 1
            elapsed = monotonic() - started
            stats = summarize(episodes) if len(episodes) else {"episodes": 0}
            row = dict(
                phase="league", run_update=update, elapsed_s=elapsed, map=args.map,
                transitions=update * args.lanes * args.steps,
                transitions_per_s=args.lanes * args.steps / (monotonic() - batch_started),
                mean_reward=float(rollout.reward.mean()),
                reach_rate=stats.get("outcomes", {}).get("reached", 0) / len(episodes) if len(episodes) else None,
                sides={"fixedwing": optimizer_stats}, **stats,
            )
            append_json(args.out / "metrics.jsonl", row)
            print(json.dumps(row, allow_nan=False), flush=True)
            if elapsed >= next_snapshot:
                save(checkpoints / f"{update:06d}.pt", brain, sim_version=SIM_VERSION)
                next_snapshot += args.snapshot_s
        save(checkpoints / f"{update:06d}.pt", brain, sim_version=SIM_VERSION)
        atomic_json(args.out / "complete.json", {"update": update, "elapsed_s": monotonic() - started})
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--map", choices=MAPS, default="flat", help="Simplicity baseline on the spec's flat map")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lanes", type=int, required=True, help="batch size for the available hardware")
    parser.add_argument("--steps", type=int, default=BrainConfig().context, help="brain steps per PPO rollout (P3)")
    parser.add_argument("--seconds", type=float, required=True, help="wall-clock PPO budget in seconds")
    parser.add_argument("--snapshot-s", type=float, required=True, help="checkpoint interval in wall-clock seconds")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.lanes, args.steps, args.seconds, args.snapshot_s) <= 0:
        parser.error("lane count, rollout length, duration and snapshot interval must be positive")
    train(args)


if __name__ == "__main__":
    main()
