"""Evaluate each promoted checkpoint against fixed anchors on held-out airframes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

import torch

from policy.api import load
from sim.api import SIM_VERSION
from train.league.common import MAPS, SIDES, append_json, load_pool, make_env, map_config, split_bank, summarize, teachers
from train.league.residual import PilotMix
from train.pilot.model import load_pilot

from .play import Player, play

BASELINES = (("teacher", "teacher"), ("bc", "teacher"), ("teacher", "bc"))
ANCHORS = ("teacher", "bc", "random")


def read_rows(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


def gate_matches(brains):
    fw, quad = map(Player, teachers())
    return [(fw, quad), (Player(brains[0]), quad), (fw, Player(brains[1]))]


def paired_eval(resources, brains, episodes, seed):
    rows = {}
    for name, pool, cfg in resources:
        matches = gate_matches(brains)
        indices = torch.arange(episodes, device=pool.device).repeat(len(matches))
        env = make_env(name, pool, cfg, len(indices), pool.device, seed, auto_reset=False, env_indices=indices)
        try:
            paired = play(env, matches, episodes)
        finally:
            env.close()
        rows[name] = [summarize(columns) for columns in paired]
    return rows


def panel_matches(bc, current, initial, current_pilot=None, initial_pilot=None):
    teacher_pairs = tuple(map(Player, teachers()))
    opponents = (
        dict(teacher=teacher_pairs[0], bc=Player(bc[0]), random=Player(teacher_pairs[0].model, True)),
        dict(teacher=teacher_pairs[1], bc=Player(bc[1]), random=Player(teacher_pairs[1].model, True)),
    )
    for i in range(len(SIDES)):
        opponents[i]["current"] = (
            opponents[i]["bc"] if current is bc else Player(current[i], pilot=current_pilot if i == 0 else None)
        )
        if initial is not None:
            opponents[i]["early"] = Player(initial[i], pilot=initial_pilot if i == 0 else None)
    keys = dict.fromkeys((*BASELINES, ("current", "current")))
    for anchor in (*ANCHORS, *(() if initial is None else ("early",))):
        keys["current", anchor] = None
        keys[anchor, "current"] = None
    groups, positions = [], {}
    for key in keys:
        pair = tuple(opponents[i][label] for i, label in enumerate(key))
        if pair not in groups:
            groups.append(pair)
        positions[key] = groups.index(pair)
    return groups, positions


def checkpoint_pair(root, directory, device):
    return tuple(load(root / directory / f"{side}.pt", device=device, sim_version=SIM_VERSION) for side in SIDES)


def evaluate_round(root, resources, request, episodes, replay_count, seed, early_dir=None):
    started = perf_counter()
    if request is None:
        groups, positions = [tuple(map(Player, teachers()))], {("teacher", "teacher"): 0}
        metadata = dict(label="teachers", phase="calibration", update=0, run_update=0)
        replay_index = 0
    else:
        directory = request.parent
        device, config = resources[0][1].device, resources[0][2]
        bc = checkpoint_pair(root, "bc", device)
        current = bc if directory.name == "bc" else checkpoint_pair(root, directory, device)
        early = checkpoint_pair(root, early_dir, device) if early_dir else None
        paths = [path / "residual.pt" if path else None for path in (directory, early_dir)]
        pilots = [load_pilot(path, config, device) if path and path.is_file() else None for path in paths]
        groups, positions = panel_matches(bc, current, early, *pilots)
        metadata = json.loads(request.read_text())
        replay_index = positions["current", "current"]
    label = metadata["label"]
    output = root / "recorded" / label
    rows = []
    for name, pool, cfg in resources:
        indices = torch.arange(episodes, device=pool.device).repeat(len(groups))
        sample_start = replay_index * episodes
        log_mask = (torch.arange(len(indices), device=pool.device) >= sample_start)
        log_mask &= torch.arange(len(indices), device=pool.device) < sample_start + min(replay_count, episodes)
        pilot = PilotMix(cfg)
        pilot.groups = [
            (pair[0].pilot, torch.arange(i * episodes, (i + 1) * episodes, device=pool.device))
            for i, pair in enumerate(groups) if pair[0].pilot is not None
        ]
        env = make_env(
            name, pool, cfg, len(indices), pool.device, seed, auto_reset=False, env_indices=indices,
            log_mask=log_mask if replay_count else None, log_dir=output / name, pilot=pilot if pilot.groups else None,
        )
        try:
            results = [summarize(columns) for columns in play(env, groups, episodes)]
        finally:
            env.close()
        for pair, position in positions.items():
            rows.append(dict(map=name, fixedwing=pair[0], quad=pair[1], bank_sha256=pool.bank_hash,
                             held_out_designs=len(pool.bank), **results[position]))

    primary = []
    for row in rows:
        if row["fixedwing"] == "current" and row["quad"] in ANCHORS:
            primary.append(row["win_rates"]["fixedwing"])
        if row["quad"] == "current" and row["fixedwing"] in ANCHORS:
            primary.append(row["win_rates"]["quad"])
    record = dict(metadata, seed=seed, anchor_mean=sum(primary) / len(primary) if primary else None, matches=rows,
                  eval_wall_s=perf_counter() - started)
    if replay_count:
        replay = root / "replays" / f"{label}.html"
        replay.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "sim.tools.replay_viewer", str(output), "--out", str(replay)], check=True
        )
        record["replay"] = str(replay.relative_to(root))
    append_json(root / "evals.jsonl", record)
    print(json.dumps({"label": label, "anchor_mean": record["anchor_mean"], "wall_s": record["eval_wall_s"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # OPEN: no source. A first panel balances interval width, GPU cost and replay file size.
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--replays", type=int, default=2, help="episode replays per map")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bank-limit", type=int, help="read this many candidate rows per map from the confirmed bank")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--teachers-only", action="store_true", help="record the paired teachers without training")
    parser.add_argument("--poll-s", type=float, default=5.0)  # OPEN: no source. Worker polling cadence.
    args = parser.parse_args()
    if args.episodes < 1 or args.replays < 0 or args.poll_s <= 0:
        parser.error("expected positive episodes and poll interval and nonnegative replay count")

    torch.set_num_threads(2)  # Simulator benchmark CPU setting.
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    resources = []
    training_banks = {} if args.teachers_only else json.loads((args.out / "training_designs.json").read_text())
    for name in MAPS:
        pool = load_pool(name, args.device, limit=args.bank_limit)
        split_bank(pool, held_out=True, excluded=training_banks.get(name, ()))
        resources.append((name, pool, map_config(name, args.config)))
        print(f"{name}: {len(pool.bank)} held-out truth designs", flush=True)

    if args.teachers_only:
        evaluate_round(args.out, resources, None, args.episodes, args.replays, args.seed)
        return

    if not any(row["label"] == "teachers" for row in read_rows(args.out / "evals.jsonl")):
        evaluate_round(args.out, resources, None, args.episodes, args.replays, args.seed)
    while True:
        requests = sorted(args.out.glob("checkpoints/*/ready.json"))
        if (args.out / "bc/ready.json").is_file():
            requests.insert(0, args.out / "bc/ready.json")
        evaluated = {row["label"] for row in read_rows(args.out / "evals.jsonl")}
        early = next((p.parent for p in requests if p.parent.name != "bc"), None)
        for request in requests:
            if json.loads(request.read_text())["label"] in evaluated:
                continue
            initial = early if early is not None and request.parent not in (early, args.out / "bc") else None
            evaluate_round(args.out, resources, request, args.episodes, args.replays, args.seed, initial)
        if not args.watch or (args.out / "training_done.json").is_file():
            return
        sleep(args.poll_s)


if __name__ == "__main__":
    main()
