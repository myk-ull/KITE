"""Build and inspect a batch of raw or O7 truth decks."""

import argparse
from pathlib import Path

import numpy as np

from aerodeck.grammar import sample
from . import DeckBuilder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="ensemble checkpoint; omit only with --truth")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--raw", type=Path, help="raw .npy or an O7 shard with a raw key")
    source.add_argument("--truth", type=Path, help="build directly from this O7 shard")
    parser.add_argument("--limit", type=int, default=8, help="project inspection batch size")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trim-speed", type=float, action="append", help="diagnostic speed in m/s, repeatable")
    parser.add_argument("--with-controller", action="store_true")
    parser.add_argument("--step-test", action="store_true")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.truth is None and args.checkpoint is None:
        parser.error("--checkpoint is required unless using --truth")
    builder = DeckBuilder(args.checkpoint, device=args.device)
    options = dict(with_controller=args.with_controller, with_step_test=args.step_test,
                   trim_speeds=args.trim_speed)
    if args.truth:
        with np.load(args.truth, allow_pickle=False) as shard:
            tables = {key: shard[key][:args.limit] for key in ("static", "rates", "controls", "mask", "refs")}
            deck = builder.build_from_tables(shard["raw"][:args.limit], tables, **options)
    else:
        if args.raw is None:
            raw = sample(args.limit, phase="seed")
        elif args.raw.suffix == ".npz":
            with np.load(args.raw, allow_pickle=False) as shard:
                raw = shard["raw"][:args.limit]
        else:
            raw = np.load(args.raw, allow_pickle=False)
            raw = raw[:args.limit] if raw.ndim > 1 else raw
        deck = builder.build(raw, **options)
    print(f"source {deck.provenance['source']}, batch {len(deck)}, device {deck.static.device}")
    print(f"numerically valid {int(deck.valid.sum())}/{len(deck)}; "
          f"trimmed {int(deck.trim.ok.sum())}/{deck.trim.ok.numel()}; "
          f"tier-1 passes {int(deck.labels['tier1'].sum())}/{int(deck.labels['tier1_evaluated'].sum())} evaluated")
    print(f"catalogue mass data present {int(deck.validity['part_data_ok'].sum())}/{len(deck)}")
    print("trim speed m/s", deck.trim.speed.cpu().tolist())
    print("tier-2 levels", deck.labels["tier2"].cpu().tolist())
    if args.with_controller:
        print("CARE solutions", int(deck.labels["lqr_ok"].sum()))


if __name__ == "__main__":
    main()
