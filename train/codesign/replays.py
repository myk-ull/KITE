"""Record and compare the two published co-design winners on paired starts."""

import argparse
import json
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import torch

from aerodeck.grammar.design import RAW_FIELDS
from fixedwing.api import DEFAULT_CHECKPOINT, DEFAULT_TRUST
from policy.api import load
from sim.api import SIM_VERSION
from sim.replay import read_episode
from train.league.common import SIDES, make_env

from .evaluation import Evaluator, play

ROLES = ("baseline", "evolved")
TRACKS = (("fixedwing", "truth"), ("quad", "truth"), ("marker", "truth"))


def read_winners(run):
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if any(role not in best["roles"] for role in ROLES):
        raise ValueError(f"{run}/best.pt must contain both the baseline and evolved winners")
    if tuple(best["raw_fields"]) != tuple(RAW_FIELDS):
        raise ValueError(f"{run}/best.pt raw fields differ from the design grammar")
    positions = [best["roles"].index(role) for role in ROLES]
    hashes = tuple(best["design_hash"][index] for index in positions)

    # The search publishes the ledger before best.pt. During a live run the
    # ledger may already contain a later generation than the checkpoint read here.
    with (run / "generations.jsonl").open() as stream:
        history = [json.loads(line) for line in stream if line.strip()]
    for row in reversed(history):
        records = (row["baseline"]["best"], row["evolved_best"])
        if records == tuple(best["details"][role] for role in ROLES):
            return best["raw"][positions], hashes, best["metadata"], row
    raise ValueError(f"{run}/best.pt winners do not match any published generation")


def load_brains(args, metadata):
    paths = {side: args.brains / f"{side}.pt" for side in SIDES}
    inputs = dict(paths, geometry=args.config, surrogate=DEFAULT_CHECKPOINT, trust=DEFAULT_TRUST)
    for key, path in inputs.items():
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != metadata["sha256"][key]:
                raise ValueError(f"{path} differs from the co-design run's {key} input")
    brains = tuple(load(paths[side], device=args.device, sim_version=SIM_VERSION) for side in SIDES)
    if tuple(brain.side for brain in brains) != SIDES:
        raise ValueError("brain checkpoint sides do not match their filenames")
    return brains


def record_games(work, args, evaluator, generation, hashes):
    episodes = work / "episodes"
    episodes.mkdir()
    for map_name, (cfg, terrain, pool, rows, gates) in evaluator.maps.items():
        if not gates.all().item() or tuple(pool.hashes[index] for index in rows.tolist()) != hashes:
            raise ValueError(f"{map_name}: winners did not register with their published design hashes")
        # Both roles share the marker band and the source run's baseline-bank
        # timeout. Physics-rate logs include every sample used to judge contact.
        cfg = replace(cfg, logging=replace(cfg.logging, hz=cfg.clock.hz), pool=pool.cfg)
        timeout = generation["maps"][map_name]["timeout_tick"]
        for role, row in zip(ROLES, rows, strict=True):
            output = work / f"{map_name}-{role}"
            # The native recorder keys its files by (lane ID, episode index).
            # Separate batches preserve the same RNG keys without log collisions.
            env = make_env(
                map_name, pool, cfg, args.starts, args.device, evaluator.seed,
                terrain=terrain, auto_reset=False, timeout_tick=timeout,
                log_mask=[True] * args.starts, log_dir=output,
            )
            try:
                print(f"Recording {map_name} {role.upper()} on {args.starts} starts", flush=True)
                play(env, row[None], evaluator.brains, args.starts)
            finally:
                env.close()
            for index in range(args.starts):
                name = f"{map_name}-start{index + 1}-{role.upper()}"
                (output / "episodes" / f"{index}-0").rename(episodes / name)
    return episodes


def measure_game(path, expected_id, expected_hash):
    header, streams = read_episode(path)
    if header["episode_id"] != [expected_id, 0] or header["design_hash"] != expected_hash:
        raise ValueError(f"{path.name}: recorded episode ID or design hash differs from the requested game")
    tracks = {key: {} for key in TRACKS}
    for row in streams:
        key = row["body"], row["kind"]
        if key in tracks:
            tracks[key][row["t"]] = (row["x"], row["y"], row["z"])
    wing, quad, marker = tracks.values()
    times = sorted(wing)
    hz = header["manifest"]["config"]["clock"]["hz"]
    ticks = round(header["t_end"] * hz)
    if (
        len(times) != ticks + 1 or times[0] != 0 or times[-1] != header["t_end"]
        or quad.keys() != wing.keys() or marker.keys() != wing.keys()
    ):
        raise ValueError(f"{path.name}: expected complete synchronized truth tracks")
    offsets = torch.tensor([wing[t] for t in times], dtype=torch.float64)
    offsets -= torch.tensor([quad[t] for t in times], dtype=torch.float64)
    distances = offsets.norm(dim=-1)
    closest = distances[distances.isfinite()].min().item()
    reached = pq.read_table(path / "events.parquet", columns=["t"], filters=[("event", "=", "reached")])
    return (wing[0], quad[0], marker[0]), (header["outcome"], min(reached["t"].to_pylist(), default=None), closest)


def write_summary(path, episodes, args, seed, generation, hashes):
    lines = [
        "# Co-design replay comparison",
        "",
        f"Run `{args.run}` · published generation {generation['generation']} · device `{args.device}`",
        f"· seed {seed} · {args.starts} paired starts per map.",
        "",
        f"Baseline best `{hashes[0]}` and all-time evolved best `{hashes[1]}` use the supplied frozen league brains",
        "and the co-design surrogate decks. The one-based start labels use the run's lane IDs beginning at zero.",
        "Paired games share spawn positions and marker position. Each airframe uses its own launch trim.",
        "Closest approach is the minimum 3D center-to-center distance at the recorded physics ticks",
        "from launch through termination. A dash indicates no reach event.",
        "",
        "[Open the replay viewer](index.html)",
        "",
        "| Map | Start | Baseline outcome | Reach (s) | Closest (m) | Evolved outcome | Reach (s) | Closest (m) |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for map_name in generation["maps"]:
        for index in range(args.starts):
            pair = []
            for role, design_hash in zip(ROLES, hashes, strict=True):
                name = f"{map_name}-start{index + 1}-{role.upper()}"
                pair.append(measure_game(episodes / name, index, design_hash))
            if pair[0][0] != pair[1][0]:
                raise ValueError(f"{map_name} start {index + 1}: the paired launch positions differ")
            cells = [map_name, str(index + 1)]
            for _, (outcome, reach_s, closest) in pair:
                cells.extend((outcome, "—" if reach_s is None else f"{reach_s:.2f}", f"{closest:.2f}"))
            lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--brains", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="League geometry JSON used by the source run")
    parser.add_argument("--starts", type=int, default=8, help="Number of paired starts per map")
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.starts < 1:
        parser.error("--starts must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("--device mps requires an available PyTorch MPS backend")

    torch.set_num_threads(2)  # Small CPU batches, matching sim.bench.
    raw, hashes, metadata, generation = read_winners(args.run)
    seed = metadata["settings"]["seed"]
    print(f"Generation {generation['generation']}: baseline {hashes[0]}, evolved {hashes[1]}, seed {seed}", flush=True)
    brains = load_brains(args, metadata)
    evaluator = Evaluator(args.config, args.device, raw.to(args.device), brains, args.starts, seed)

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".recording-", dir=args.out) as directory:
        work = Path(directory)
        episodes = record_games(work, args, evaluator, generation, hashes)
        write_summary(work / "summary.md", episodes, args, seed, generation, hashes)
        subprocess.run(
            [sys.executable, "-m", "sim.tools.replay_viewer", str(episodes), "--out", str(work / "index.html")],
            check=True,
        )
        previous = args.out / "episodes"
        if previous.exists():
            previous.rename(work / "previous-episodes")
        episodes.rename(previous)
        for name in ("index.html", "summary.md"):
            (work / name).replace(args.out / name)
    print(f"Wrote {len(evaluator.maps) * len(ROLES) * args.starts} games to {args.out}", flush=True)


if __name__ == "__main__":
    main()
