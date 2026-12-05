"""Replay one logged episode from its seed, raw design, and 10 Hz Goals."""

import argparse
from hashlib import file_digest
from pathlib import Path

import torch

from contracts.api import CONTRACT_VERSION, log_schema
from contracts.api import messages as msg
from fixedwing.api import DEFAULT_BANK, DEFAULT_CHECKPOINT, DEFAULT_TRUST, DeckPool

from .config import config_from_dict
from .env import GameEnv, load_terrain
from .version import SIM_VERSION
from .world.terrain import FlatGround


def read_episode(episode_dir):
    import pyarrow.parquet as pq

    path = Path(episode_dir)
    header = pq.read_table(path / "header.parquet").to_pylist()[0]
    streams = pq.read_table(path / "streams.parquet", filters=[("frame", "=", "game")]).to_pylist()
    return header, streams


def replay_episode(
    episode_dir,
    device="cpu",
    *,
    checkpoint=DEFAULT_CHECKPOINT,
    trust_region=DEFAULT_TRUST,
    bank=DEFAULT_BANK,
    pool=None,
    pilot=None,
    quad=None,
    terrain=None,
    output=None,
    truth_tables=None,
):
    """An explicit pool may contain externally prepared truth decks for re-flight."""
    header, streams = read_episode(episode_dir)
    provenance = header["manifest"]
    if header["sim_version"] != SIM_VERSION:
        raise ValueError(f"episode uses SIM_VERSION {header['sim_version']}")
    if header["contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"episode uses CONTRACT_VERSION {header['contract_version']}")
    cfg = config_from_dict(provenance["config"])
    env_id, ep_id = header["episode_id"]
    count = provenance["timeout_tick"]
    if terrain is None:
        terrain = (
            FlatGround(header["terrain_datum_m"])
            if header["terrain_id"] == FlatGround.name
            else load_terrain(cfg, device)
        )
    if terrain.sha256 != header["terrain_hash"] or terrain.datum_m != header["terrain_datum_m"]:
        raise ValueError("replay terrain differs from the recorded terrain")
    if pool is None:
        pool = DeckPool.load(
            device,
            checkpoint=checkpoint,
            trust_region=trust_region,
            bank=bank,
            rho=provenance["deck_rho"],
            dt=cfg.clock.dt,
            cfg=cfg.pool,
            initial_designs=[header["design"]],
        )
        if (pool.checkpoint_hash, pool.trust_hash) != (provenance["checkpoint_sha256"], provenance["trust_sha256"]):
            raise ValueError("replay checkpoint or trust region differs from the recorded inputs")
    if truth_tables is not None:
        with Path(truth_tables).open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        tables = torch.load(truth_tables, map_location="cpu", weights_only=True)
        pool = pool.with_truth_tables(header["design"], tables, source_sha256=digest)
    env = GameEnv(
        cfg,
        1,
        device,
        header["seed"],
        pool,
        quad,
        pilot,
        terrain,
        auto_reset=False,
        log_mask=None if output is None else [True],
        log_dir=output,
        env_indices=[env_id],
        episode_offsets=[ep_id],
        timeout_tick=count,
        compile_physics=provenance.get("physics_backend") == "torch.compile",
    )
    if env.pilot.hash != header["pilot_hash"] or env.quad.hash != header["quad_hash"]:
        raise ValueError("replay pilot or quad model differs from the recorded model")
    env.reset(designs=[header["design"]])
    goals = {"fixedwing": {}, "quad": {}}
    hz, decimation = cfg.clock.hz, cfg.clock.ticks_per_step
    for row in streams:
        if row["kind"] == "goal_raw" and row["t"] > 0:
            tick = round(row["t"] * hz)
            step = (tick - 1) // decimation
            goals[row["body"]][step] = [row[column] for column in log_schema.TRAJECTORY_COLUMNS[1:]]
    steps = sorted(goals["fixedwing"])
    if not steps or steps != list(range(len(steps))) or set(steps) != goals["quad"].keys():
        raise ValueError("episode is missing one or more Goal samples")
    for step in steps:
        _, _, done, info = env.step([goals["fixedwing"][step]], [goals["quad"][step]])
        if done.item():
            break
    env.close()
    last = next(row for row in reversed(streams) if row["body"] == "fixedwing" and row["kind"] == "truth")
    recorded = torch.tensor([last[key] for key in log_schema.TRAJECTORY_COLUMNS[1:]], dtype=torch.float32)
    observed = torch.cat((info["truth"]["fw"]["pos"], info["truth"]["fw"]["vel"]), -1).cpu().squeeze(0)
    info["replay"] = {
        "outcome_matches": msg.OUTCOME_NAMES[info["outcome"].item()] == header["outcome"],
        "final_fixedwing_pos_vel_bitwise": torch.equal(observed.view(torch.int32), recorded.view(torch.int32)),
    }
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--fallback-bank", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--truth-tables", type=Path, help="offline aerodeck A.4 tables for this episode's design")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    result = replay_episode(
        args.episode_dir,
        args.device,
        checkpoint=args.checkpoint,
        bank=None if args.fallback_bank else args.bank,
        output=args.out,
        truth_tables=args.truth_tables,
    )
    print(
        msg.OUTCOME_NAMES[result["outcome"].item()],
        msg.REASON_NAMES[result["reason"].item()],
        f"at {result['tick'].item()} ticks",
    )
    print(result["replay"])


if __name__ == "__main__":
    main()
