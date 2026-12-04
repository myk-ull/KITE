"""Compare attached-polar drag and Section 11 derived metrics on O7 holdouts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aerodeck import schema
from aerodeck.validate.acceptance import Scores
from aerodeck.validate.reporting import report_header, write_report
from .data import TESTS, load_data, verify_holdouts
from .ensemble import load_ensemble
from .loss import ATTACHED_SLICE
from .model import BETA_ZERO, DELTA_ZERO, DRAG
from .train import batches

MODULE = "aerodeck.surrogate.drag_report"


def _polar_metrics(pred, target):
    cl, cd = target["static"][:, :2, ATTACHED_SLICE, BETA_ZERO].flatten(2).unbind(1)
    fitted_cl, fitted_cd = pred["static"][:, :2, ATTACHED_SLICE, BETA_ZERO].flatten(2).unbind(1)
    valid = cd > 0
    minimum = cd.masked_fill(~valid, torch.inf).argmin(-1, keepdim=True)
    ratio = (cl / torch.where(valid, cd, 1)).masked_fill(~valid, -torch.inf)
    maximum, best = ratio.max(-1, keepdim=True)
    fitted_ratio = (fitted_cl / fitted_cd).masked_fill(fitted_cd <= 0, -torch.inf).amax(-1)
    rows = valid.any(-1)
    return {
        "Truth CD at truth min-CD knot": cd.gather(-1, minimum)[rows, 0],
        "Predicted CD at truth min-CD knot": fitted_cd.gather(-1, minimum)[rows, 0],
        "Truth CD at truth max-L/D knot": cd.gather(-1, best)[rows, 0],
        "Predicted CD at truth max-L/D knot": fitted_cd.gather(-1, best)[rows, 0],
        "Truth max L/D": maximum[rows, 0],
        "Predicted max L/D": fitted_ratio[rows],
        "Signed max L/D error": fitted_ratio[rows] - maximum[rows, 0],
        "Absolute max L/D error": (fitted_ratio[rows] - maximum[rows, 0]).abs(),
    }


def _control_metrics(pred, target):
    cd = target["static"][:, DRAG, ATTACHED_SLICE, BETA_ZERO][:, None, None]
    fitted_cd = pred["static"][:, DRAG, ATTACHED_SLICE, BETA_ZERO][:, None, None]
    truth = target["controls"][:, :, DRAG, :, ATTACHED_SLICE]
    fitted = pred["controls"][:, :, DRAG, :, ATTACHED_SLICE]
    nonzero = torch.arange(len(schema.DELTA_NORM), device=truth.device) != DELTA_ZERO
    valid = (target["mask"][:, :, None, None, None] & nonzero[None, None, :, None, None]
             & (cd > 0))
    relative = (fitted - truth) / torch.where(cd > 0, cd, 1)
    # Use one relative RMSE per design so extra available channels do not give
    # a design greater influence on the reported percentiles.
    count = valid.flatten(1).sum(-1)
    rms = ((relative.square() * valid).flatten(1).sum(-1) / count.clamp_min(1)).sqrt()
    return rms[count > 0], int(((cd + truth <= 0) & valid).sum()), int(
        ((fitted_cd + fitted <= 0) & valid).sum()), int(count.sum())


def _append_summary(lines, scores, metrics, nonpositive_truth, nonpositive_pred, control_points):
    lines.extend(("| Metric | Median | P95 | Designs |", "|---|---:|---:|---:|"))
    for name, parts in metrics.items():
        values = np.concatenate(parts)
        median, p95 = np.percentile(values, (50, 95)) if len(values) else (np.nan, np.nan)
        lines.append(f"| {name} | {median:.5g} | {p95:.5g} | {len(values):,} |")
    lines.extend(("", "Nonpositive total CD at single-control knots "
                  f"(truth / prediction / evaluated) is {nonpositive_truth:,} / {nonpositive_pred:,} / "
                  f"{control_points:,}.",
                  f"Neutral-point absolute P95 is {scores.neutral_p95()[0]:.3%} MAC.", "",
                  "| Derived sign | Agreement | Matched / total |", "|---|---:|---:|"))
    for name, (hit, total) in scores.sign.items():
        value = f"{hit / total:.3%}" if total else "—"
        lines.append(f"| {name} | {value} | {hit:,} / {total:,} |")
    lines.append("")


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", action="append", choices=TESTS, help="default: all Section 11 holdouts")
    parser.add_argument("--limit", type=int, help="limit designs per split, ordered by hash")
    # Project choice: match the default batch size for Section 11 acceptance.
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    opts = parser.parse_args(argv)
    if opts.batch_size < 1 or (opts.limit is not None and opts.limit < 1):
        parser.error("--batch-size and --limit must be positive")

    data = load_data(opts.data)
    lines = report_header("Held-out drag comparison", MODULE)
    lines.extend(("Static metrics use the Section 6.2 neutral-control, zero-sideslip, attached-flow "
                  "polar over all O3 speed knots. Control ΔCD RMSE is relative to the truth neutral drag "
                  "at each attached-flow knot and uses present channels at nonzero deflections.", ""))
    for checkpoint in opts.checkpoint:
        model = load_ensemble(checkpoint, opts.device)
        verify_holdouts(data, model.held_out)
        lines.extend((f"## {checkpoint}", ""))
        for name in opts.split or TESTS:
            group = data.split[name]
            indices = group[np.argsort(data.hashes[group])][:opts.limit]
            lines.extend((f"### {name} ({len(indices):,} designs)", ""))
            if not len(indices):
                lines.extend(("No eligible designs in this split.", ""))
                continue
            scores = Scores()
            metrics = defaultdict(list)
            truth_count = pred_count = points = 0
            for batch in batches(indices, opts.batch_size):
                target = data.to_batch(batch, opts.device)
                pred = model(data.features[batch].to(opts.device), target["mask"], target["refs"], uncertainty=False)
                scores.aero(pred, target)
                values = _polar_metrics(pred, target)
                delta_rms, truth_bad, pred_bad, control_points = _control_metrics(pred, target)
                values["Relative ΔCD RMSE"] = delta_rms
                for key, value in values.items():
                    metrics[key].append(value.cpu().numpy())
                truth_count += truth_bad
                pred_count += pred_bad
                points += control_points
            _append_summary(lines, scores, metrics, truth_count, pred_count, points)
    write_report(opts.output, lines)


if __name__ == "__main__":
    main()
