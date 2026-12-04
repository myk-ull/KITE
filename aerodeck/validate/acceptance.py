"""Compute the three section 11 held-out acceptance sets and O5 gates."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from aerodeck import schema
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.trim import trim
from aerodeck.surrogate.data import TESTS, load_data, verify_holdouts
from aerodeck.surrogate.loss import ATTACHED, DELTA_DX, derived
from aerodeck.surrogate.model import CONTROL_PAIRS, SYMMETRIC_CHANNELS, TABLES, even_controls
from aerodeck.surrogate.train import batches
from .closed_loop import comparison
from .pairs import pair
from .reporting import REPORTS, report_header, write_report

# Section 15 O5 adopts all of section 11's pre-registered bars.
SIGN_BAR = 0.99
NEUTRAL_BAR = 0.02
ALPHA_BAR = 0.5
ELEVATOR_BAR = 1.0
LABEL_BAR = 0.97
EVEN = even_controls().tolist()


class Scores:
    def __init__(self):
        self.errors = {}
        self.sign = defaultdict(lambda: [0, 0])
        self.errors_by_speed = defaultdict(list)
        self.hits = {}
        self.truth_trims = defaultdict(int)
        self.labels = np.zeros((2, 2), dtype=np.int64)
        self.label_covered = 0
        self.sampled_trim = 0
        self.label_unknown = 0
        self.neutral = []
        self.neutral_truth_missing = 0
        self.variance = []
        self.distance = []
        self.ood = []

    @property
    def table_score(self):
        values = [np.sqrt(sse / norm) for sse, norm in self.errors.values() if norm > 0]
        return float(np.mean(values)) if values else float("nan")

    def _sign(self, name, pred, target):
        match = pred.sign() == target.sign()
        row = self.sign[name]
        row[0] += int(match.sum())
        row[1] += match.numel()

    def aero(self, pred, target):
        device = target["static"].device
        attached = torch.as_tensor(ATTACHED, device=device)
        for key, alpha_axis in zip(TABLES, (2, 2, 4)):
            empty_shape = (len(schema.CHANNELS), len(schema.COEFFS)) if key == "controls" else (target[key].shape[1],)
            squared = torch.stack(((pred[key] - target[key]).square(), target[key].square()), dim=0)
            if key == "controls":
                # Compare all six raw coefficients at both deflection signs.
                # Any generator residual outside section 7.3's symmetry is visible.
                squared *= target["mask"][None, :, :, None, None, None, None]
            for region, index in (("attached", attached), ("post-stall", ~attached)):
                values = squared.index_select(alpha_axis + 1, index.nonzero().flatten())
                n_channel_axes = len(empty_shape)
                summed = values.flatten(2 + n_channel_axes).sum(-1).sum(1).cpu().numpy()
                if key == "controls":
                    names = [f"{channel}/{coef}" for channel in schema.CHANNELS for coef in schema.COEFFS]
                else:
                    names = schema.COEFFS if key == "static" else schema.RATE_COEFFS
                for name, result in zip(names, summed.reshape(2, -1).T):
                    slot = key, region, name
                    self.errors[slot] = self.errors.get(slot, 0) + result

        true_q, pred_q = derived(target), derived(pred)
        for key in ("Cm_alpha", "Cn_beta", "Cl_beta"):
            self._sign(key, pred_q[key], true_q[key])
        for i, j in CONTROL_PAIRS:
            present = target["mask"][:, i]
            key = "curvature" if EVEN[i][j] else "power"
            name = f"{schema.CHANNELS[i]}/{schema.COEFFS[j]} {key}"
            self._sign(name, pred_q[key][present, i, j], true_q[key][present, i, j])
        truth_np, pred_np = true_q["neutral_chords"], pred_q["neutral_chords"]
        defined = torch.isfinite(truth_np)
        err = torch.where(torch.isfinite(pred_np), (pred_np - truth_np).abs(), torch.inf)
        self.neutral.append(err[defined].cpu().numpy())
        self.neutral_truth_missing += int((~defined).sum())
        if "spread" in pred:
            self.variance.append(pred["spread"].cpu().numpy())
            self.distance.append(pred["distance"].cpu().numpy())
            self.ood.append(pred["ood"].cpu().numpy())

    def runtime(self, truth, pred):
        on_true_grid = trim(pred, truth.trim.speed)
        self.sampled_trim += len(truth)
        n_speed = truth.trim.speed.shape[-1]
        valid_trim = truth.trim.ok & on_true_grid.ok
        elevator, has_power = _elevator_at_truth_trim(truth)
        for i in range(n_speed):
            mask = valid_trim[:, i]
            error = (truth.trim.alpha[:, i] - on_true_grid.alpha[:, i]).abs().rad2deg()
            self.errors_by_speed["alpha", i].append(error[mask].cpu().numpy())
            self.errors_by_speed["speed", i].append(truth.trim.speed[mask, i].cpu().numpy())
            diff = (truth.trim.controls[:, i, :-1] - on_true_grid.controls[:, i, :-1])
            err = diff.gather(-1, elevator[:, i, None]).squeeze(-1).abs().rad2deg()
            self.errors_by_speed["elevator", i].append(err[mask & has_power[:, i]].cpu().numpy())
            self.hits[i] = self.hits.get(i, 0) + int(mask.sum())
            self.truth_trims[i] += int(truth.trim.ok[:, i].sum())
        compared = truth.labels["tier1_evaluated"] & pred.labels["tier1_evaluated"]
        counts = (2 * truth.labels["tier1"][compared].long() + pred.labels["tier1"][compared].long())
        self.labels += counts.bincount(minlength=4).reshape(2, 2).cpu().numpy()
        self.label_covered += int(compared.sum())
        self.label_unknown += int((~compared).sum())

    def neutral_p95(self):
        values = np.concatenate(self.neutral) if self.neutral else np.empty(0)
        finite = values[np.isfinite(values)]
        if not len(values):
            return float("nan"), 0, 0
        # Treat an undefined prediction on a defined truth target as infinite
        # error. Quantile interpolation against infinity must remain infinite.
        rank = 0.95 * (len(values) - 1)  # Section 11's 95th percentile.
        if rank > len(finite) - 1:
            return float("inf"), len(finite), len(values)
        quantile = float(np.quantile(finite, rank / (len(finite) - 1))) if len(finite) > 1 else float(finite[0])
        return quantile, len(finite), len(values)


def _elevator_at_truth_trim(deck):
    # Project choice: compare the strongest symmetric pitch channel per trim
    # point, using its neutral-command change per physical radian.
    speed, alpha = deck.trim.speed, deck.trim.alpha
    steps = alpha.new_tensor([-DELTA_DX, DELTA_DX])[None, None, :, None].expand(
        1, 1, 2, len(schema.CHANNELS))
    samples, _ = deck._control_interp(
        deck._controls, deck._indices[:, None, None, None], steps,
        alpha[..., None, None], speed[..., None, None], channel_index=deck._channels, ordered=True,
    )
    pitch = samples[..., schema.COEFFS.index("Cm")]
    limit = deck.deflection_max[:, None, :]
    power = ((pitch[:, :, 1] - pitch[:, :, 0]) / (2 * DELTA_DX * limit)).abs()
    symmetric = torch.as_tensor([c in SYMMETRIC_CHANNELS for c in range(len(schema.CHANNELS))],
                                device=power.device)
    eligible = deck.mask[:, None] & symmetric & (power > 0) & torch.isfinite(power)
    return power.masked_fill(~eligible, -torch.inf).argmax(-1), eligible.any(-1)


def _quantile(parts, fraction):
    values = np.concatenate(parts) if parts else np.empty(0)
    finite = np.isfinite(values)
    if not finite.any():
        return float("nan"), 0, len(values)
    return float(np.quantile(values[finite], fraction)), int(finite.sum()), len(values)


def _gate(value, threshold, *, prefer_high=False):
    if np.isnan(value):
        return "unevaluated"
    return ("pass" if value >= threshold else "fail") if prefer_high else ("pass" if value <= threshold else "fail")


def evaluate(data, builder, indices, *, batch_size=128, runtime=True, toy=False):
    from aerodeck.grammar import aero_features
    scores = Scores()
    for batch in batches(indices, batch_size):
        target = data.to_batch(batch, builder.device)
        if runtime:
            truth_deck, fitted_deck = pair(builder, data, batch, toy=toy, target=target)
            scores.aero(fitted_deck._aero, target)
            scores.runtime(truth_deck, fitted_deck)
        else:
            raw = torch.from_numpy(data.data["raw"][batch]).to(builder.device)
            prediction = builder.ensemble(aero_features(raw), target["mask"], target["refs"], table_std=False)
            scores.aero(prediction, target)
    return scores


def _display(value, spec):
    return format(value, spec) if np.isfinite(value) else "undefined"


def describe(scores, lines, runtime):
    lines += [f"Mean NRMSE over nonzero channels = {_display(scores.table_score, '.6g')}.", ""]
    lines.extend(("| Table | Alpha region | Channel | NRMSE |", "|---|---|---|---:|"))
    for (key, region, name), (error, norm) in scores.errors.items():
        rate = f"{np.sqrt(error / norm):.6g}" if norm > 0 else ("0 (zero scale)" if error == 0 else "undefined")
        lines.append(f"| {key} | {region} | {name} | {rate} |")
    lines += ["", "| Derived sign | Agreement | Matched / total | O5 |", "|---|---:|---:|---|"]
    for name, (hits, count) in scores.sign.items():
        value = hits / count if count else np.nan
        lines.append(f"| {name} | {_display(value, '.3%')} | {hits} / {count} | {_gate(value, SIGN_BAR, prefer_high=True)} |")
    neutral, found, total = scores.neutral_p95()
    neutral_text = "infinite" if np.isinf(neutral) else _display(neutral, ".3%")
    lines += ["", f"Neutral-point absolute p95 is {neutral_text} MAC "
              f"({found}/{total} finite predictions where truth is defined, "
              f"{scores.neutral_truth_missing} undefined truth points), O5 {_gate(neutral, NEUTRAL_BAR)}."]
    if scores.ood:
        p50_distance, _, _ = _quantile(scores.distance, 0.5)
        p50_spread, _, _ = _quantile(scores.variance, 0.5)
        lines += ["", f"OOD fraction {np.concatenate(scores.ood).mean():.3%}. "
                  f"Median normalized spread {p50_spread:.4g}, median geometry distance {p50_distance:.4g}."]
    if runtime:
        lines += ["", "| Truth speed slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (degrees) | Elevator p95 (degrees) | O5 α/elevator |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for i, hits in scores.hits.items():
            alpha, _, _ = _quantile(scores.errors_by_speed["alpha", i], 0.95)
            elevator, n_e, _ = _quantile(scores.errors_by_speed["elevator", i], 0.95)
            speed, _, _ = _quantile(scores.errors_by_speed["speed", i], 0.5)
            lines.append(f"| {i + 1} | {_display(speed, '.3g')} | {scores.truth_trims[i]}/{scores.sampled_trim} | {hits} | "
                         f"{_display(alpha, '.3g')} | {_display(elevator, '.3g')} ({n_e}) | {_gate(alpha, ALPHA_BAR)} / {_gate(elevator, ELEVATOR_BAR)} |")
        agreement = scores.labels.trace() / scores.label_covered if scores.label_covered else np.nan
        lines += ["", f"Tier-1 agreement {_display(agreement, '.3%')} over {scores.label_covered} evaluated pairs, "
                  f"{scores.label_unknown} unevaluated, O5 {_gate(agreement, LABEL_BAR, prefer_high=True)}.",
                  f"Confusion matrix (truth rows, prediction columns, false then true) `{scores.labels.tolist()}`."]
    lines.append("")


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", required=True, type=Path, help="original O7 corpus (repeatable)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default=REPORTS / "acceptance.md", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="limit per split for a smoke run")
    parser.add_argument("--split", choices=("val", *TESTS), action="append",
                        help="repeatable split selection; by default evaluate the three test sets")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--closed-loop-designs", type=int, default=4,
                        help="maximum flights per split from the first scoring batch; 0 disables")
    parser.add_argument("--toy-runtime", action="store_true", help="use synthetic controlled mass/power fixtures")
    opts = parser.parse_args(argv)
    data = load_data(opts.data)
    builder = DeckBuilder(opts.checkpoint, device=opts.device)
    verify_holdouts(data, builder.ensemble.held_out)
    lines = report_header("Aero-deck acceptance", "aerodeck.validate.acceptance")
    lines += ["Scores compare the ensemble with the generator or the supplied synthetic corpus. "
              "See the M0 anchor report for generator-to-publication error.",
              "Channel NRMSE uses the raw truth RMS, including any generator residual outside the imposed symmetry. "
              "The α grid's dense segment defines attached flow.",
              "Control signs use the centered slope for symmetric and odd responses and the centered second "
              "difference for even responses. The vertical channel assumes a centered rudder or a "
              "mirror-symmetric twin-fin pair at β = 0.",
              f"Tables only = {opts.tables_only}. Synthetic runtime = {opts.toy_runtime}. Limit = {opts.limit}. "
              f"Corpus contains {len(data.hashes)} finite unique designs.", ""]
    for name in opts.split or TESTS:
        group = data.split[name]
        idx = group[np.argsort(data.hashes[group])][:opts.limit]
        role = "validation" if name == "val" else "held-out"
        lines += [f"## {name}", "", f"{len(idx)} of {len(group)} {role} designs.", ""]
        if len(idx) == 0:
            lines += ["Unevaluated because the corpus has no designs in this split.", ""]
            continue
        print(f"scoring {name}: {len(idx)}", flush=True)
        scores = evaluate(data, builder, idx, batch_size=opts.batch_size, runtime=not opts.tables_only,
                          toy=opts.toy_runtime)
        describe(scores, lines, not opts.tables_only)
        if not opts.tables_only and opts.closed_loop_designs > 0:
            truth, pred = pair(builder, data, idx[:opts.batch_size], toy=opts.toy_runtime,
                               with_step_test=False)
            result = comparison(truth, pred, limit=opts.closed_loop_designs)
            lines += ["Thirty-second same-LQR comparison", "",
                      *(f"- {key.replace('_', ' ')} = {value:.6g}" for key, value in result.items()), ""]
    write_report(opts.output, lines)


if __name__ == "__main__":
    main()
