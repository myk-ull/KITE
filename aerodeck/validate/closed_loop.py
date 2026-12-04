"""Compare 30 s trajectories with the same initial state, LQR and maneuver."""

import argparse
from pathlib import Path

import numpy as np
import torch

from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.control import deck_lqr
from aerodeck.runtime.sim import DEFAULT_DT, fly
from aerodeck.surrogate.data import TESTS, load_data, verify_holdouts
from .reporting import REPORTS, report_header, write_report

# Section 11 maneuver duration. Other scripts and timestep are project choices
# specified in runtime/sim.py.
DURATION = 30.0


def comparison(truth, predicted, *, dt=DEFAULT_DT, limit=None, trim_slot=None):
    n_slots = truth.trim.speed.shape[-1]
    center = n_slots // 2
    if trim_slot is None:
        # Project choice: prefer the middle truth trim, or the nearest usable
        # slot if that point did not trim or cannot support the truth LQR.
        slots = sorted(range(n_slots), key=lambda i: abs(i - center))
    elif 0 <= trim_slot < n_slots:
        slots = [trim_slot]
    else:
        raise ValueError(f"trim_slot must be in [0, {n_slots})")
    trim_ok = truth.trim.ok[:, slots]
    eligible = torch.nonzero(trim_ok.any(-1) & predicted.valid).flatten()
    n_eligible = len(eligible)
    if not n_eligible:
        return dict(tested=0, eligible=0)
    gains, good = deck_lqr(truth, eligible)
    candidates = good[:, slots] & trim_ok[eligible]
    flown = torch.nonzero(candidates.any(-1)).flatten()
    if limit is not None:
        flown = flown[:limit]
    if not len(flown):
        return dict(tested=0, eligible=n_eligible)
    slot = torch.as_tensor(slots, device=eligible.device)[candidates[flown].int().argmax(-1)]
    rows = eligible[flown]
    gain = gains[flown, slot]
    initial = truth.trim.state[rows, slot]
    inputs = truth.trim.controls[rows, slot]
    # Project choice: save a navigation state every 0.1 s or at the final step.
    stride = max(1, round(0.1 / dt))
    kwargs = dict(duration=DURATION, dt=dt, script="maneuver", record_every=stride)
    reference = fly(truth.subset(rows), initial, inputs, gain, **kwargs)
    candidate = fly(predicted.subset(rows), initial, inputs, gain, **kwargs)
    finite = reference.finite & candidate.finite
    positions = (reference.history[..., :3] - candidate.history[..., :3]).norm(dim=-1)
    v_error = (reference.history[..., 3:6] - candidate.history[..., 3:6]).norm(dim=-1)
    qa, qb = reference.history[..., 6:10], candidate.history[..., 6:10]
    dot = (qa * qb).sum(-1, keepdim=True)
    # Chord-to-great-circle conversion is accurate near zero divergence.
    gap = (qa - torch.where(dot >= 0, qb, -qb)).norm(dim=-1)
    angle = (4 * (gap / 2).clamp(0, 1).asin()).rad2deg()

    def p95(value):
        return float(value[finite].quantile(0.95)) if bool(finite.any()) else float("nan")

    return dict(tested=len(rows), eligible=n_eligible, finite=int(finite.sum()),
                true_outside=int(reference.outside.sum()), pred_outside=int(candidate.outside.sum()),
                final_position_p95_m=p95(positions[-1]), peak_position_p95_m=p95(positions.amax(0)),
                final_velocity_p95_ms=p95(v_error[-1]), peak_attitude_p95_deg=p95(angle.amax(0)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, action="append", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", default=REPORTS / "closed_loop.md", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=TESTS, default="test_random")
    parser.add_argument("--designs", type=int, default=16, help="project smoke/validation sample limit")
    parser.add_argument("--limit", type=int, help="limit actual flights among the sampled designs")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--toy-runtime", action="store_true", help="use the synthetic mass/power fixture")
    opts = parser.parse_args(argv)
    data = load_data(opts.data)
    builder = DeckBuilder(opts.checkpoint, device=opts.device)
    verify_holdouts(data, builder.ensemble.held_out)
    # Pick a stable subset regardless of parquet/shard row order.
    ordered = data.split[opts.split]
    idx = ordered[np.argsort(data.hashes[ordered])][:opts.designs]
    lines = report_header("Closed-loop comparison", "aerodeck.validate.closed_loop")
    lines += [f"Split `{opts.split}`, {DURATION:g} s, integration step {opts.dt:g} s.",
              "Starting state, trim inputs and LQR are shared and come from the true deck.", ""]
    if len(idx) == 0:
        lines.append("No designs in the requested split.")
    else:
        from .pairs import pair
        true, predicted = pair(builder, data, idx,
                               toy=opts.toy_runtime, with_step_test=False)
        result = comparison(true, predicted, dt=opts.dt, limit=opts.limit)
        lines.extend(f"- {key.replace('_', ' ')} = {value:.6g}" for key, value in result.items())
    write_report(opts.output, lines)


if __name__ == "__main__":
    main()
