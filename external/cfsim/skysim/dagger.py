#!/usr/bin/env python3
"""DAgger on top of the BC+GPS network (see skysim/dagger.py): roll out the network, label every visited state
with the autopilot in shadow mode, aggregate, retrain, evaluate closed-loop; repeat.

    .venv/bin/python dagger.py                         # MLP: 5 rounds -> models/dagger/round{1..5}.pt, models/bc_dagger.pt (~7 min)
    .venv/bin/python dagger.py --rounds 5 --warm-start
    .venv/bin/python dagger.py --rounds 1 --beta 0.5 --no-eval --out /tmp/x.pt

Defaults: init = models/bc_gps.pt, base data = data/bc_dataset.npz (re-collect with collect.py if missing),
per round the BC collection mix (96 envs x 8 named scenarios + 384 random, 7500 steps = 150 s each), every
2nd control step kept (4.3 M samples per round), beta = 0 (pure network rollouts), retrain from scratch
(10 epochs, train_bc.py recipe), closed-loop eval 128 flights/scenario, seed 0, after every round.
Per-round log: models/dagger/log.json.

Memory models (skysim/bc_memory.py; round 0 = BC on the base data, trained here; 3 rounds by default):

    .venv/bin/python dagger.py --arch stack     # -> models/dagger_stack/round{0..3}.pt + log.json, models/bc_stack.pt
    .venv/bin/python dagger.py --arch gru       # -> models/dagger_gru/round{0..3}.pt + log.json, models/bc_gru.pt
    .venv/bin/python dagger.py --arch gru --rounds 5 --resume   # extend an existing run (re-collects old rounds)

The shipped models/bc_stack.pt and models/bc_gru.pt are round 5 (`--rounds 5`; both were still improving at
round 3): stack ~20 min, GRU ~31 min on this machine (training from host memory dominates).

(rollouts keep full-rate 50 Hz sequences of every 2nd env + the executed previous action; same 4.3 M rows
per round as the MLP's every-2nd-step.)
"""
from __future__ import annotations

import argparse
import os
import sys

from skysim import bc_data, dagger


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="mlp", choices=dagger.ARCHS,
                    help="mlp (memoryless, default), stack (frame stack + previous action) or gru")
    ap.add_argument("--rounds", type=int, default=None, help="default 5 (mlp) / 3 (stack, gru)")
    ap.add_argument("--init", default=None,
                    help="network to start from (round 0); default models/bc_gps.pt for mlp, for stack/gru "
                         "round 0 is trained on the base data")
    ap.add_argument("--data", default="data/bc_dataset.npz", help="base BC dataset (round 0 data)")
    ap.add_argument("--out", default=None, help="copy of the last round's network (default models/bc_dagger.pt, "
                                                "models/bc_stack.pt, models/bc_gru.pt)")
    ap.add_argument("--ckpt-dir", default=None, help="per-round checkpoints + log.json (default models/dagger, "
                                                     "models/dagger_stack, models/dagger_gru)")
    ap.add_argument("--env-stride", type=int, default=None, help="stack/gru: keep every k-th env's sequence (2)")
    ap.add_argument("--lags", default=None, help="stack: comma-separated history lags in control steps "
                                                 "(default 5,10,25,50,100,200,400)")
    ap.add_argument("--no-prev-action", action="store_true", help="stack/gru: no previous-action input")
    ap.add_argument("--gru-hidden", type=int, default=None)
    ap.add_argument("--gru-every", type=int, default=None, help="GRU update every k control steps (default 5)")
    ap.add_argument("--gru-windows", type=int, default=None, help="BPTT windows per batch (default 64)")
    ap.add_argument("--gru-burn-s", type=float, default=None, help="burn-in seconds (default 10)")
    ap.add_argument("--gru-win-s", type=float, default=None, help="loss window seconds (default 5)")
    ap.add_argument("--arch-epochs", type=int, default=None, help="stack/gru training epochs (default 10)")
    ap.add_argument("--envs-per-scenario", type=int, default=bc_data.DEFAULT_ENVS_PER_SCENARIO,
                    help="rollout envs per named scenario per round (default %(default)s)")
    ap.add_argument("--random-envs", type=int, default=bc_data.DEFAULT_RANDOM_ENVS,
                    help="rollout envs for 'random' per round (default %(default)s)")
    ap.add_argument("--steps", type=int, default=bc_data.DEFAULT_STEPS,
                    help="control steps per rollout env (default %(default)s = 150 s)")
    ap.add_argument("--stride", type=int, default=2, help="keep every k-th control step of the rollouts")
    ap.add_argument("--beta", type=float, action="append",
                    help="per-round probability of executing the expert action (per env and step); repeat once "
                         "per round, missing rounds = 0 (default: 0 for all rounds)")
    ap.add_argument("--no-sync-cmd", action="store_true",
                    help="don't tell the shadow autopilot which load factor was actually executed")
    ap.add_argument("--warm-start", action="store_true", help="fine-tune the previous network instead of retraining")
    ap.add_argument("--epochs", type=int, default=10, help="epochs when retraining from scratch")
    ap.add_argument("--warm-epochs", type=int, default=4)
    ap.add_argument("--warm-lr", type=float, default=1e-3)
    ap.add_argument("--eval-n", type=int, default=128, help="flights per scenario for the per-round eval")
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="keep rounds already in --ckpt-dir (checkpoint + log entry), re-collect their rollouts to "
                         "rebuild the aggregate and continue training from the first missing round")
    ap.add_argument("--save-rounds-data", default=None,
                    help="save the DAgger-collected samples (all rounds; aggregate = base + this) to this .npz")
    args = ap.parse_args(argv)
    suffix = {"mlp": "", "stack": "_stack", "gru": "_gru"}[args.arch]
    if args.rounds is None:
        args.rounds = 5 if args.arch == "mlp" else 3
    if args.init is None and args.arch == "mlp":
        args.init = "models/bc_gps.pt"
    args.out = args.out or {"mlp": "models/bc_dagger.pt", "stack": "models/bc_stack.pt", "gru": "models/bc_gru.pt"}[args.arch]
    args.ckpt_dir = args.ckpt_dir or f"models/dagger{suffix}"
    arch_kw = {}
    if args.arch != "mlp":
        if args.no_prev_action:
            arch_kw["use_prev_action"] = False
        if args.arch_epochs:
            arch_kw["epochs"] = args.arch_epochs
    if args.arch == "stack" and args.lags is not None:
        arch_kw["lags"] = [int(v) for v in args.lags.split(",") if v.strip()]
    if args.arch == "gru":
        for k, v in (("hidden", args.gru_hidden), ("every", args.gru_every), ("windows", args.gru_windows),
                     ("burn_s", args.gru_burn_s), ("win_s", args.gru_win_s)):
            if v is not None:
                arch_kw[k] = v
    if not os.path.exists(args.data):
        ap.error(f"{args.data} missing: run collect.py first")
    if args.init is not None and not os.path.exists(args.init):
        ap.error(f"{args.init} missing: run train_bc.py first")
    print(f"DAgger ({args.arch}{' ' + str(arch_kw) if arch_kw else ''}): {args.rounds} rounds from "
          f"{args.init or 'round 0 trained on the base data'}, base data {args.data}, "
          f"{args.envs_per_scenario} envs x 8 + {args.random_envs} random x {args.steps} steps per round, "
          + (f"stride {args.stride}" if args.arch == "mlp" else
             f"full-rate sequences of every {args.env_stride or 2}nd env") +
          f", beta {args.beta or 0}, sync_cmd {not args.no_sync_cmd}, "
          f"{'warm start' if args.warm_start else 'retrain from scratch'}", flush=True)
    dagger.run(args.data, args.init, rounds=args.rounds, out=args.out, ckpt_dir=args.ckpt_dir,
               envs_per_scenario=args.envs_per_scenario, random_envs=args.random_envs, steps=args.steps,
               stride=args.stride, betas=args.beta, sync_cmd=not args.no_sync_cmd, warm_start=args.warm_start,
               epochs=args.epochs, warm_epochs=args.warm_epochs, warm_lr=args.warm_lr,
               eval_n=0 if args.no_eval else args.eval_n, eval_seed=args.eval_seed, seed=args.seed,
               save_rounds_data=args.save_rounds_data, log_path=os.path.join(args.ckpt_dir, "log.json"),
               workers=args.workers, arch=args.arch, arch_kw=arch_kw or None, env_stride=args.env_stride,
               resume=args.resume)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
