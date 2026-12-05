"""Compare completed PPO checkpoints with fixed-wing baselines on held-out designs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from fixedwing.api import DEFAULT_CHECKPOINT
from policy.api import FixedWingTeacher, load
from sim.api import SIM_VERSION
from train.evals.panel import read_rows
from train.league.common import append_json, split_bank
from train.sanity.common import load_pool, make_env
from train.sanity.evaluate import evaluate


def record_checkpoint(args, name, pool, model, misses):
    failed = {row["lane"] for row in misses}
    selected = list(range(args.record))
    if all(lane in failed for lane in selected):
        closest = min(misses, key=lambda row: row["closest_m"])["lane"]
        example = next((lane for lane in range(args.episodes) if lane not in failed), closest)
        if example not in selected:
            selected[-1] = example

    ids = torch.tensor(selected, device=pool.device)
    designs = pool.bank[ids % len(pool.bank)]
    mask = torch.ones_like(ids, dtype=torch.bool)
    env = make_env(name, pool, len(ids), args.seed, config=args.config, auto_reset=False,
                   env_indices=ids, log_mask=mask, log_dir=args.run / "recorded")
    try:
        evaluate(env, model, designs=designs)
    finally:
        env.close()


def panel(args):
    root = args.run
    run = json.loads((root / "run.json").read_text())
    checkpoints = sorted((root / "checkpoints").glob("[0-9]*.pt"))
    if not checkpoints or checkpoints[0].stem != "000000":
        raise FileNotFoundError("the panel needs the initial checkpoint, 000000.pt")
    previous = read_rows(root / "evals.jsonl")
    if previous and any((row["seed"], row["episodes"]) != (args.seed, args.episodes) for row in previous):
        raise ValueError("the panel seed and episode count must match its existing evaluations")
    evaluated = {row["run_update"] for row in previous}
    last = json.loads((root / "complete.json").read_text())["update"] if (root / "complete.json").exists() else None
    record = bool(args.record and last is not None and not (root / "recorded" / "episodes").exists())
    if not record and all(int(path.stem) in evaluated for path in checkpoints):
        return

    torch.set_num_threads(2)  # Simulator benchmark CPU setting.
    name = run["map"]
    pool = load_pool(name, args.device, args.checkpoint)
    artifact_hash = run.get("bank_artifact_sha256")
    if artifact_hash is not None and pool.bank_hash != artifact_hash:
        raise ValueError("held-out evaluation requires the same confirmed bank artifact used for training")
    full_bank = pool.bank
    split_bank(pool, held_out=False)
    if pool.bank_hash != run["bank_sha256"]:
        raise ValueError("held-out evaluation requires the training run's gated bank split")
    pool.set_bank(full_bank)
    split_bank(pool, held_out=True)
    timings = {row["run_update"]: row["elapsed_s"] for row in read_rows(root / "metrics.jsonl")}

    def fly(model, label, *, sample=False):
        env = make_env(name, pool, args.episodes, args.seed, config=args.config, auto_reset=False)
        try:
            stats = evaluate(env, model, sample=sample)
        finally:
            env.close()
        stats.update(map=name, fixedwing=label, quad="parked")
        return stats

    baselines = previous[0]["matches"][1:] if previous else None
    if baselines is None:
        initial = load(checkpoints[0], device=args.device, sim_version=SIM_VERSION)
        torch.manual_seed(args.seed)
        baselines = [fly(FixedWingTeacher(), "teacher"), fly(initial, "random", sample=True)]
        for baseline in baselines:
            del baseline["misses"]
    for path in checkpoints:
        update = int(path.stem)
        record_this = record and update == last
        if update in evaluated and not record_this:
            continue
        started = perf_counter()
        model = load(path, device=args.device, sim_version=SIM_VERSION)
        result = fly(model, "current")
        misses = result.pop("misses")
        if record_this:
            record_checkpoint(args, name, pool, model, misses)
        if update in evaluated:
            continue
        elapsed = timings.get(update, 0)
        row = {
            "label": f"PPO update {update} · {elapsed / 60:.1f} min", "run_update": update, "elapsed_s": elapsed,
            "seed": args.seed, "episodes": args.episodes, "eval_wall_s": perf_counter() - started,
            "heldout_designs": len(pool.bank), "matches": [result, *baselines],
        }
        if record_this:
            row["replay"] = "sanity_latest.html"
        append_json(root / "evals.jsonl", row)
        print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--record", type=int, default=0, help="record example lanes for the final checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.record < 0 or args.record > args.episodes:
        parser.error("episode count must be positive, with 0 to that many recorded lanes")
    panel(args)


if __name__ == "__main__":
    main()
