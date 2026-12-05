"""Shared simulation setup and run-file utilities for training and evaluation."""

from dataclasses import dataclass, replace
from math import sqrt
import json
import os
from pathlib import Path

import torch

from contracts.api import messages as msg
from policy.api import FixedWingTeacher, QuadTeacher
from quadcopter.api import FittedQuad, QuadConfig
from sim.api import GameEnv, SimConfig, load_config
from train.pilot.site import MAPS, load_pool

SIDES = ("fixedwing", "quad")


@dataclass(frozen=True)
class BankSplit:
    holdout_stride: int = 5  # OPEN: no source. Reserve one in five rows within each layout.


def teachers():
    return FixedWingTeacher(), QuadTeacher()


def map_config(name, config=None):
    cfg = load_config(config) if config else SimConfig()
    return replace(cfg, world=replace(cfg.world, flat_ground=name == "flat"))


def make_env(name, pool, cfg, n, device, seed, **kwargs):
    env = GameEnv(cfg, n, device, seed, pool=pool, quad=FittedQuad(QuadConfig(), n, device), **kwargs)
    if env.terrain.name != name:
        env.close()
        raise ValueError(f"expected {name} terrain, found {env.terrain.name}")
    return env


def split_bank(pool, held_out, excluded=(), config=BankSplit()):
    """Use a deterministic layout-stratified split and exclude training hashes."""
    rows = pool.bank.cpu().tolist()
    families = pool.rows["layout"][pool.bank].cpu().tolist()
    excluded = set(excluded)
    counts = {}
    train, eval_rows = [], []
    for row, family in zip(rows, families, strict=True):
        counts[family] = counts.get(family, 0) + 1
        if counts[family] % config.holdout_stride == 0:
            if pool.hashes[row] not in excluded:
                eval_rows.append(row)
        else:
            train.append(row)
    selected = eval_rows if held_out else train
    if not selected:
        raise ValueError("bank cannot provide the requested training or held-out split")
    pool.set_bank(torch.tensor(selected, device=pool.device))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def append_json(path, row):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def wilson(wins, n):
    if not n:
        return None
    z = 1.959963984540054  # Standard normal quantile for a two-sided 95% interval.
    p = wins / n
    center = p + z**2 / (2 * n)
    spread = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return [(center - spread) / (1 + z**2 / n), (center + spread) / (1 + z**2 / n)]


def episode_columns(env, info):
    indices = torch.arange(len(msg.EVENT_NAMES), device=env.device)
    reasons = info["reason"][:, None] == indices + 1
    outcomes = info["outcome"][:, None] == torch.arange(len(msg.OUTCOME_NAMES), device=env.device)
    wins = info["winner"][:, None] == torch.tensor((msg.FIXEDWING, msg.QUAD), device=env.device)
    return torch.cat((
        outcomes, reasons, info["events"], wins, info["time_s"][:, None],
        (info["outcome"] != info["outcome_est"])[:, None],
    ), dim=-1)


def summarize(columns):
    outcomes, reasons, events, wins, duration, disagreement = columns.sum(0).cpu().split(
        (len(msg.OUTCOME_NAMES), len(msg.EVENT_NAMES), len(msg.EVENT_NAMES), 2, 1, 1)
    )
    n = len(columns)
    counts = lambda names, values: dict(zip(names, values.int().tolist(), strict=True))
    return {
        "episodes": n,
        "wins": counts(SIDES, wins),
        "win_rates": {side: int(win) / n for side, win in zip(SIDES, wins, strict=True)},
        "win_ci95": {side: wilson(int(win), n) for side, win in zip(SIDES, wins, strict=True)},
        "outcomes": counts(msg.OUTCOME_NAMES, outcomes),
        "reasons": counts(msg.EVENT_NAMES, reasons),
        "events": counts(msg.EVENT_NAMES, events),
        "mean_episode_s": float(duration) / n,
        "truth_estimate_disagreement": int(disagreement) / n,
    }
