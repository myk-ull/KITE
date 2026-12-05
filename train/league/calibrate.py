"""Sweep and independently confirm S3 start geometry with the frozen teachers."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from train.evals.play import Player, play

from .common import MAPS, append_json, load_pool, make_env, map_config, summarize, teachers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--map", action="append", choices=MAPS)
    # OPEN: no source. Initial screening count. Use a separate larger confirmation run.
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--bank-limit", type=int, help="limit registered rows per map for a screening run")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, help="report the start in this geometry file (G1 report-only, S22)")
    parser.add_argument("--candidate", nargs="+", type=float, action="append",
                        metavar="VALUE", help="min/max range, AGL, heading, quad inner/outer, optional bearing min/max")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.config) == bool(args.candidate):
        parser.error("give either --config or --candidate")
    if args.episodes < 1 or any(len(row) not in (6, 8) for row in args.candidate or ()):
        parser.error("use a positive episode count and six or eight values per candidate")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)  # Simulator benchmark CPU setting.
    for name in args.map or MAPS:
        pool = load_pool(name, args.device, limit=args.bank_limit)
        for values in args.candidate or [None]:
            base = map_config(name, args.config)
            if values is None:
                config = base
            else:
                params = dict(zip(asdict(base.start), values[:6]))
                if len(values) == 8:
                    params["quad_relative_bearing_deg"] = tuple(values[6:])
                config = replace(base, start=replace(base.start, **params))
            start = perf_counter()
            env = make_env(name, pool, config, args.episodes, args.device, args.seed, auto_reset=False)
            try:
                episodes, = play(env, [tuple(map(Player, teachers()))], args.episodes)
                stats = summarize(episodes)
            finally:
                env.close()
            result = dict(map=name, seed=args.seed, start=asdict(config.start), wall_s=perf_counter() - start,
                          bank_sha256=pool.bank_hash, gated_designs=len(pool.bank), **stats)
            append_json(args.out, result)
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
