"""Stage candidate designs for aether truth confirmation and publish a packed bank."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from aerodeck.grammar import RAW_FIELDS
from fixedwing.api import SITE_RHO
from train.league.common import atomic_json

SEA_LEVEL_RHO = 1.225  # ISA sea-level density, plan-sim §9.1.


def candidates(rows, output):
    if rows.ndim != 2 or not len(rows) or rows.shape[1] != len(RAW_FIELDS) or not rows.isfinite().all():
        raise ValueError("expected finite raw grammar designs")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save({"raw": rows.detach().to(device="cpu", dtype=torch.float32), "raw_fields": list(RAW_FIELDS)}, temporary)
    os.replace(temporary, output)


def confirm(request, output, checkpoint, workers, device, cache):
    """The existing truth confirmer screens trust, layout, and flight gates."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        result = Path(folder) / "audit.pt"
        subprocess.run([
            sys.executable, "-m", "aerodeck.validate.confirm", "--bank", str(request),
            "--densities", str(SITE_RHO), str(SEA_LEVEL_RHO), "--out", str(result),
            "--checkpoint", str(checkpoint), "--cache-dir", str(cache), "--workers", str(workers),
            "--device", device,
        ], check=True)
        artifact = torch.load(result, weights_only=True, map_location="cpu")
        packed = torch.zeros_like(artifact["accept_mask"])
        packed[artifact["truth_rows"]] = True
        accepted = artifact["accept_mask"] & packed
        report = {"candidates": len(accepted), "confirmed_both_maps": int(accepted.sum()), "published": bool(accepted.any())}
        if report["published"]:
            # DeckPool consumes these tables directly. Restrict both density
            # selections to accepted rows so the two map banks agree.
            artifact["accept_mask"] = accepted
            artifact["density_pass"] &= accepted[:, None]
            torch.save(artifact, result)
            os.replace(result, output)
        atomic_json(output.with_suffix(".json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("--raw", type=Path, required=True, help="PyTorch artifact with a raw design tensor")
    stage.add_argument("--out", type=Path, required=True)
    verify = sub.add_parser("confirm")
    verify.add_argument("--request", type=Path, required=True)
    verify.add_argument("--out", type=Path, required=True)
    verify.add_argument("--checkpoint", type=Path, required=True)
    verify.add_argument("--cache", type=Path, required=True)
    verify.add_argument("--workers", type=int, required=True)
    verify.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    args = parser.parse_args()
    if args.command == "stage":
        candidates(torch.load(args.raw, weights_only=True, map_location="cpu")["raw"], args.out)
    else:
        print(confirm(args.request, args.out, args.checkpoint, args.workers, args.device, args.cache))


if __name__ == "__main__":
    main()
