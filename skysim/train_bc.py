#!/usr/bin/env python3
"""Train the behaviour-cloning MLP on data/bc_dataset.npz (see skysim/bc_policy.py).

    .venv/bin/python train_bc.py                                   # 20 inputs -> models/bc_gps.pt ("BC+GPS")
    .venv/bin/python train_bc.py --n-inputs 19 --out models/x.pt   # v1 layout (no baro_minus_gps feature)
    .venv/bin/python train_bc.py --epochs 10 --device cpu
    .venv/bin/python train_bc.py --drop-failed                     # train only on successful/unfinished flights
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from skysim import bc_data, bc_policy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/bc_dataset.npz")
    ap.add_argument("--out", default="models/bc_gps.pt",
                    help="output checkpoint (models/bc_mlp.pt is the original 19-input v1 model - don't overwrite)")
    ap.add_argument("--n-inputs", type=int, default=None,
                    help="use only the first N feature columns (default: all; 19 = v1 layout)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05, help="AdamW decoupled weight decay")
    ap.add_argument("--input-noise", type=float, default=0.0,
                    help="Gaussian noise (std, in normalised input units) added to inputs during training")
    ap.add_argument("--activation", default="tanh", choices=("tanh", "relu", "silu"), help="hidden activation")
    ap.add_argument("--val-frac", type=float, default=0.1, help="fraction of EPISODES held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (mps > cuda > cpu), cpu, mps, cuda")
    ap.add_argument("--drop-failed", action="store_true",
                    help="exclude crashed / out-of-bounds / timeout flights from the training set")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    data = bc_data.load(args.data)
    print(f"loaded {args.data} in {time.perf_counter() - t0:.1f}s")
    print(bc_data.summary(data))
    model, info = bc_policy.train(data, epochs=args.epochs, batch=args.batch, lr=args.lr, weight_decay=args.weight_decay,
                                  input_noise=args.input_noise, activation=args.activation, val_frac=args.val_frac,
                                  seed=args.seed, device=args.device, drop_failed=args.drop_failed,
                                  n_inputs=args.n_inputs)
    extra = {"dataset": args.data, "dataset_samples": int(data["obs"].shape[0]),
             "dataset_flights": int(data["ep_outcome"].shape[0]), "dataset_meta": str(data["meta"])}
    bc_policy.save_model(model, args.out, info, extra)
    names = bc_policy.ACTION_FIELDS
    print(f"\ntrained {info['epochs']} epochs in {info['train_time_s']:.1f}s on {info['device']}; saved {args.out}")
    print(f"{'action':<18} {'std':>8} {'train MSE':>10} {'val MSE':>10} {'train nMSE':>10} {'val nMSE':>10} "
          f"{'train R2':>9} {'val R2':>8} {'val MAE':>9}")
    for i, nm in enumerate(names):
        print(f"{nm:<18} {info['act_std'][i]:8.4f} {info['train']['mse'][i]:10.5f} {info['val']['mse'][i]:10.5f} "
              f"{info['train']['nmse'][i]:10.4f} {info['val']['nmse'][i]:10.4f} {info['train']['r2'][i]:9.4f} "
              f"{info['val']['r2'][i]:8.4f} {info['val']['mae'][i]:9.4f}")
    print(f"(nMSE = MSE / std^2 of that action = the training loss; MAE in rad / g / throttle fraction)")
    summary = {k: info[k] for k in ("train_time_s", "device", "n_train", "n_val", "n_val_episodes")}
    summary.update(val_r2=info["val"]["r2"], train_r2=info["train"]["r2"])
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
