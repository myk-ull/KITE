"""Compare a Torch policy with cfsim on recorded flights and a TrackTask rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cfsim.track_task import TrackTask
from runtime.mlp import MLPPolicy, file_sha256
from runtime.obs import ACTION_FIELDS, ACTION_SCALE

from quadcopter.mlp import TorchMLPPolicy

_FLIGHTS = Path(__file__).resolve().parents[2] / "external" / "cfsim" / "flights"
_DTYPES = (torch.float32, torch.float64)
_TOLERANCE = 1e-3 * ACTION_SCALE  # docs/plan-quad.md §6, V1
_ROLLOUT_N = 256  # J3 brief
_ROLLOUT_SEED = 910001  # first moving-marker evaluation seed in cfsim/train/track_eval.py


class _Comparison:
    def __init__(self, reference, pt, n):
        self.reference = reference
        self.policies = [TorchMLPPolicy.load(pt, n, "cpu", dtype=dtype) for dtype in _DTYPES]
        self.reset()

    def reset(self, mask=None):
        self.reference.reset(mask)
        for policy in self.policies:
            policy.reset(mask)
        self.max_delta = np.zeros((len(_DTYPES), len(ACTION_FIELDS)))
        self.samples = 0

    def act(self, log, target):
        expected = self.reference.act(log, target)
        for i, policy in enumerate(self.policies):
            actual = policy.act(log, target).numpy()
            delta = np.abs(actual - expected).max(axis=0)
            np.maximum(self.max_delta[i], delta, out=self.max_delta[i])
        self.samples += len(log)
        return expected


def _real_flights(reference, pt):
    comparison = _Comparison(reference, pt, 1)
    totals = np.zeros_like(comparison.max_delta)
    samples = 0
    paths = sorted(_FLIGHTS.glob("*/flight.npz"))
    for path in paths:
        with np.load(path, allow_pickle=False) as flight:
            if "phase" not in flight:
                print(f"Skipped {path.parent.name}: telemetry only, no recorded policy phase")
                continue
            # deploy/runner.py stores phase codes using the flight's meta.json phase order.
            phases = json.loads(path.with_name("meta.json").read_text())["phases"]
            rows = flight["phase"][:, 0] == phases.index("policy")
            if not rows.any():
                print(f"Skipped {path.parent.name}: no policy rows")
                continue
            logs = flight["log"][rows]
            targets = np.concatenate((flight["target"][rows], flight["target_vel"][rows]), axis=-1)
        comparison.reset()
        for log, target in zip(logs, targets):
            comparison.act(log, target)
        samples += comparison.samples
        np.maximum(totals, comparison.max_delta, out=totals)
        yield path.parent.name, comparison.samples, comparison.max_delta.copy()
    if not samples:
        raise ValueError(f"no recorded policy rows in {_FLIGHTS}")
    yield "real flights (all)", samples, totals


def _rollout(reference, pt):
    # TrackTask defaults match training (12 s, 100 Hz, mixed spawn, two per
    # dongle, 2026.08, full extras). Use its generated moving paths (D1 types 1–3).
    task = TrackTask(_ROLLOUT_N, seed=_ROLLOUT_SEED, types=(1, 2, 3))
    log, target = task.reset()
    first_log, first_target = log.copy(), target.copy()
    comparison = _Comparison(reference, pt, _ROLLOUT_N)
    while not task.all_done:
        # Only the NumPy command drives CFEnv. Both Torch modes see identical inputs.
        action = comparison.act(log, target)
        log, target, _, _ = task.step(action)
    yield "cfsim TrackTask", comparison.samples, comparison.max_delta.copy()

    # Start a new policy episode for the air-spawn rows while keeping the other
    # rows' histories. Replay the first input only on the reset rows.
    mask = task.env.spawned_air
    comparison.reset(mask)
    comparison.act(
        np.where(mask[:, None], first_log, log),
        np.where(mask[:, None], first_target, target),
    )
    yield "cfsim masked reset", comparison.samples, comparison.max_delta.copy()


def _print_case(name, samples, max_delta):
    for dtype, delta in zip(_DTYPES, max_delta):
        label = str(dtype).removeprefix("torch.")
        values = " ".join(f"{value:>14.7g}" for value in delta)
        print(f"{name:<34} {label:>8} {samples:>9} {values}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--pt", type=Path, required=True)
    args = parser.parse_args()

    # These small CPU matrix multiplications run in one thread to avoid thread startup overhead.
    torch.set_num_threads(1)
    reference = MLPPolicy.load(args.npz)
    converted = TorchMLPPolicy.load(args.pt, 1, "cpu")
    if converted.hash != reference.weights_hash or converted.source_sha256 != file_sha256(args.npz):
        parser.error("the PT checkpoint does not match the source NPZ")
    print(f"{args.pt} | obs v{reference.obs_version} | {reference.task} | {reference.weights_hash}")
    print(f"{'input':<34} {'dtype':>8} {'rows':>9} " + " ".join(f"{k:>14}" for k in ACTION_FIELDS))
    passed = True
    for cases in (_real_flights(reference, args.pt), _rollout(reference, args.pt)):
        for name, samples, delta in cases:
            _print_case(name, samples, delta)
            passed &= bool((delta[0] <= _TOLERANCE).all() and np.isfinite(delta[1]).all())
    print("V1 float32 limits: " + ", ".join(f"{k}={v:g}" for k, v in zip(ACTION_FIELDS, _TOLERANCE)))
    print("V1 PASS" if passed else "V1 FAIL")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
