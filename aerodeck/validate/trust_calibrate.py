"""Fit and audit a section 8.4 trust region against frozen random-holdout ground truth."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from hashlib import blake2b
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from aerodeck import schema
from aerodeck.grammar import DESIGN_SPEC, sample
from aerodeck.runtime import DeckBuilder, TrustRegion
from aerodeck.runtime.trim import trim
from aerodeck.runtime.trust import (
    AUTHORITY_POWERS, DISCRETE_FIELDS, GRAMMAR_BOX, LAYOUT_FAMILIES, MOMENT_POWERS, authority_inputs,
    checkpoint_digest, control_powers, layout_ids, power_name,
)
from aerodeck.surrogate.data import load_data, verify_holdouts
from aerodeck.surrogate.loss import derived
from aerodeck.surrogate.train import batches
from .acceptance import ALPHA_BAR, ELEVATOR_BAR, LABEL_BAR, NEUTRAL_BAR, SIGN_BAR, _elevator_at_truth_trim
from .reporting import REPORTS, report_header, write_report

MODULE = "aerodeck.validate.trust_calibrate"
DERIVED_KEYS = ("Cm_alpha", "Cn_beta", "Cl_beta")
SIGN_NAMES = (*DERIVED_KEYS, *map(power_name, MOMENT_POWERS))
LABEL_INDEX = len(SIGN_NAMES)
FLAP_POWER = (("main_inboard_sym", "Cm"),)
N_SPEED = len(schema.V_MS)
# Project choices: deterministic audit partition, minimum sample support with
# one-error resolution at O5's bars, and a finite empirical search budget.
AUDIT_FRACTION = 1 / 3
MIN_SIGN_DESIGNS = 100
MIN_LABEL_PAIRS = 34
BOX_QUANTILES = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50)
CONFIDENCE_QUANTILES = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95)
COVERAGES = (0.80, 0.65, 0.50, 0.35, 0.25, 0.15, 0.10, 0.05, 0.02, 0.01, 0.0)
SEARCH_DEPTH = 10
# Project choices: a fresh reproducible Sobol sample at empty-bay mission
# settings (§3.1), and batches that fit alongside the paired CUDA trim decks.
FRESH_COUNT = 16_384
FRESH_SEED = 20261206
BATCH_SIZE = 256


def fit_audit_masks(hashes, layout):
    """Reserve the same fraction of each family with a second, independent hash."""
    audit = np.zeros(len(hashes), dtype=bool)
    for code in range(len(LAYOUT_FAMILIES)):
        family = np.flatnonzero(layout == code)
        ordered = sorted(family, key=lambda i: blake2b(
            hashes[i].encode(), digest_size=8, person=b"aero-trust-audit").digest())
        audit[ordered[:round(len(ordered) * AUDIT_FRACTION)]] = True
    return ~audit, audit


def _control_sign_counts(truth, prediction, pairs):
    true_power = control_powers(truth.controls, pairs)
    pred_power = control_powers(prediction.controls, pairs)
    channels = [schema.CHANNELS.index(channel) for channel, _ in pairs]
    present = truth.mask[:, channels, None].expand_as(true_power)
    correct = (pred_power.sign() == true_power.sign()) & torch.isfinite(pred_power) & present
    return correct.sum(-1), present.sum(-1)


def observe(builder, data, indices, batch_size):
    """Reduce paired A.4 decks to per-design data before releasing the GPU tables."""
    parts = {}
    for i, batch in enumerate(batches(indices, batch_size)):
        raw = builder._raw_batch(data.data["raw"][batch])
        truth = builder.build_from_tables(raw, data.to_batch(batch, builder.device), with_step_test=True)
        pred = builder.build(raw, with_step_test=True)
        actual, fitted = derived(truth._aero), derived(pred._aero)
        observed = torch.stack([actual[name] for name in DERIVED_KEYS], dim=1)
        estimated = torch.stack([fitted[name] for name in DERIVED_KEYS], dim=1)
        stable_hits = ((observed.sign() == estimated.sign()) & torch.isfinite(estimated)).sum(-1)
        stable_total = torch.full_like(stable_hits, N_SPEED)
        power_hits, power_total = _control_sign_counts(truth, pred, MOMENT_POWERS)
        flap_hits, flap_total = _control_sign_counts(truth, pred, FLAP_POWER)
        truth_known = truth.labels["tier1_evaluated"]
        pred_known = pred.labels["tier1_evaluated"]
        truth_fly, pred_fly = truth.labels["tier1"], pred.labels["tier1"]
        known = truth_known & pred_known
        label_hits = known & (truth_fly == pred_fly)
        x_true, x_pred = actual["neutral_chords"], fitted["neutral_chords"]
        np_err = torch.where(torch.isfinite(x_true), (x_pred - x_true).abs().nan_to_num(
            nan=torch.inf, posinf=torch.inf), torch.nan)
        at_truth = trim(pred, truth.trim.speed)
        trim_match = at_truth.ok & truth.trim.ok
        elevator, has_power = _elevator_at_truth_trim(truth)
        delta = (at_truth.controls - truth.trim.controls).gather(-1, elevator[..., None]).squeeze(-1)
        present, power = authority_inputs(pred.controls, pred.mask)
        values = dict(
            raw=raw, layout=layout_ids(raw), spread=pred.uncertainty["spread"], ood=pred.uncertainty["ood"],
            power=power, present=present, hits=torch.cat((stable_hits, power_hits, label_hits[:, None]), -1),
            totals=torch.cat((stable_total, power_total, known[:, None]), -1), flap_hits=flap_hits[:, 0],
            flap_total=flap_total[:, 0], truth_fly=truth_fly, pred_fly=pred_fly, truth_known=truth_known,
            pred_known=pred_known, np_err=np_err, truth_trim=truth.trim.ok, trim_match=trim_match,
            trim_speed=truth.trim.speed, alpha_err=(at_truth.alpha - truth.trim.alpha).abs().rad2deg(),
            delta_err=delta.abs().rad2deg(), elevator_match=trim_match & has_power,
        )
        for key, value in values.items():
            parts.setdefault(key, []).append(value.cpu().numpy())
        if i % 16 == 0:
            print(f"scored {min((i + 1) * batch_size, len(indices))}/{len(indices)} paired designs", flush=True)
    result = {key: np.concatenate(value) for key, value in parts.items()}
    classified = np.array(LAYOUT_FAMILIES)[result["layout"]]
    if not np.array_equal(classified, data.layouts[indices]):
        raise ValueError("runtime layout family and O7 index disagree")
    return result


@dataclass(frozen=True)
class Cut:
    kind: str
    index: int
    threshold: float


def base_region(rows, allowed):
    spread = rows["spread"]
    finite = spread[np.isfinite(spread)]
    if not len(finite):
        raise ValueError("calibration predictions contain no finite ensemble spreads")
    bounds = list(GRAMMAR_BOX)
    for i, variable in enumerate(DESIGN_SPEC):
        if variable.group == "mission":
            # Section 3.1 treats payload as a fixed study input. Keep its box
            # inside the observed calibration domain even if no cut improves fit.
            low, high = variable.bounds
            bounds[i] = (max(low, float(rows["raw"][:, i].min())),
                         min(high, float(rows["raw"][:, i].max())))
    return TrustRegion(tuple(bounds), allowed, (0.,) * len(AUTHORITY_POWERS), float(finite.max()))


def apply_cuts(base, cuts):
    bounds = [list(bound) for bound in base.bounds]
    floors = list(base.authority_floors)
    layouts = list(base.allowed_layouts)
    spread = base.max_spread
    for cut in cuts:
        i, value = cut.index, cut.threshold
        if cut.kind == "minimum":
            bounds[i][0] = max(bounds[i][0], value)
        elif cut.kind == "maximum":
            bounds[i][1] = min(bounds[i][1], value)
        elif cut.kind == "power":
            floors[i] = max(floors[i], value)
        elif cut.kind == "spread":
            spread = min(spread, value)
        elif cut.kind == "exclude":
            layouts.remove(LAYOUT_FAMILIES[i])
    return TrustRegion(tuple(map(tuple, bounds)), tuple(layouts), tuple(floors), spread)


def region_mask(region, rows):
    """Match TrustRegion.evaluate on the compact observed predictions."""
    raw = rows["raw"]
    bounds = np.asarray(region.bounds, dtype=raw.dtype)
    floors = np.asarray(region.authority_floors, dtype=rows["power"].dtype)
    categories = raw[:, DISCRETE_FIELDS]
    return (((raw >= bounds[:, 0]) & (raw <= bounds[:, 1])).all(-1)
            & (categories == np.round(categories)).all(-1)
            & np.isin(rows["layout"], [LAYOUT_FAMILIES.index(family) for family in region.allowed_layouts])
            & (~rows["present"] | ((rows["power"] > floors) & np.isfinite(rows["power"]))).all(-1)
            & ~rows["ood"] & np.isfinite(rows["spread"])
            & (rows["spread"] >= 0) & (rows["spread"] <= region.max_spread))


def candidate_cuts(rows, eligible, base):
    """Enumerate both tails of each field and empirical power/spread thresholds."""
    cuts = []
    masks = []
    seen = set()

    def add(cut, mask):
        # Equivalent predicates on the fitting data get a single search slot.
        if mask.all() or not mask.any():
            return
        fingerprint = np.packbits(mask).tobytes()
        if fingerprint not in seen:
            seen.add(fingerprint)
            cuts.append(cut)
            masks.append(mask)

    eligible_raw = rows["raw"][eligible]
    for i, variable in enumerate(DESIGN_SPEC):
        values = eligible_raw[:, i]
        lo, hi = variable.bounds
        if variable.kind == "continuous":
            low = np.quantile(values, BOX_QUANTILES, method="nearest")
            high = np.quantile(values, 1 - np.asarray(BOX_QUANTILES), method="nearest")
        else:
            low = high = np.unique(values)
        for value in np.unique(low):
            if lo < float(value) <= hi:
                add(Cut("minimum", i, float(value)), values >= value)
        for value in np.unique(high):
            if lo <= float(value) < hi:
                add(Cut("maximum", i, float(value)), values <= value)

    spread = rows["spread"][eligible]
    for value in np.unique(np.quantile(spread, CONFIDENCE_QUANTILES, method="nearest")):
        add(Cut("spread", 0, float(value)), spread <= value)
    for i, floor in enumerate(base.authority_floors):
        values, present = rows["power"][eligible, i], rows["present"][eligible, i]
        if present.any():
            for value in np.unique(np.quantile(values[present], CONFIDENCE_QUANTILES, method="nearest")):
                if value > floor:
                    add(Cut("power", i, float(value)), ~present | (values > value))
    for family in base.allowed_layouts:
        i = LAYOUT_FAMILIES.index(family)
        add(Cut("exclude", i, 0.), rows["layout"][eligible] != i)
    return cuts, np.array(masks, dtype=bool).reshape(len(cuts), len(eligible_raw))


def score(hits, totals):
    """Measure worst miss-to-budget ratio, with support enforced separately."""
    budgets = np.array([1 - SIGN_BAR] * LABEL_INDEX + [1 - LABEL_BAR])
    miss = np.divide(totals - hits, totals, out=np.zeros_like(totals, dtype=float), where=totals > 0)
    ratio = miss / budgets
    # A wholly absent control is inapplicable. The derived signs and Tier 1
    # are applicable to every design and must have measured support.
    minimum = np.array([MIN_SIGN_DESIGNS * N_SPEED] * LABEL_INDEX + [MIN_LABEL_PAIRS])
    required = totals > 0
    required[..., :len(DERIVED_KEYS)] = True
    required[..., LABEL_INDEX] = True
    shortfall = np.where(required, np.maximum(minimum - totals, 0) / minimum, 0)
    return ratio.max(-1), ratio.mean(-1), shortfall.max(-1)


@dataclass(frozen=True)
class Point:
    cuts: tuple
    count: int
    hits: np.ndarray
    totals: np.ndarray
    worst: float
    mean: float
    shortfall: float

    @property
    def passes(self):
        # Numerical tolerance for the exact integer ratio at a decimal bar.
        return self.worst <= 1 + np.finfo(float).eps * 16 and self.shortfall == 0

    @property
    def ranking(self):
        return (self.shortfall, max(self.worst - 1, 0), -self.count, self.mean)


def _point(cuts, sums):
    hits, totals = np.split(sums[1:], 2)
    return Point(cuts, int(sums[0]), hits, totals, *map(float, score(hits, totals)))


def search(rows, base, *, device, depth=SEARCH_DEPTH):
    """Search conjunctions, retaining parents across empirical coverage levels."""
    eligible = region_mask(base, rows)
    if not eligible.any():
        raise ValueError("the deployment OOD/grammar gate retained no fitting designs")
    cuts, masks = candidate_cuts(rows, eligible, base)
    hits, totals = rows["hits"][eligible], rows["totals"][eligible]
    weights = np.column_stack((np.ones(len(hits), dtype=np.int64), hits, totals))
    baseline = _point((), weights.sum(0))
    # Do not promote tiny point estimates even if every candidate is
    # under-supported. Keep the baseline if the entire corpus is smaller.
    min_count = min(MIN_SIGN_DESIGNS, baseline.count)
    best = baseline
    frontier = {level: baseline for level in COVERAGES if baseline.count >= level * len(eligible)}
    parents = [(baseline, np.ones(len(weights), dtype=bool))]
    print(f"searching {len(cuts)} empirical one-sided cuts on {len(weights)}/{len(eligible)} rows", flush=True)
    masks_gpu = torch.as_tensor(masks, device=device, dtype=torch.float32)
    weights_gpu = torch.as_tensor(weights, device=device, dtype=torch.float32)
    visited = {np.packbits(parents[0][1]).tobytes()}
    # The fit can have more rows than the baseline retains. Coverage cutoffs
    # always refer to all fitting designs, including checkpoint OOD cases.
    for _ in range(depth):
        options = []
        for parent, mask in parents:
            active = torch.as_tensor(mask, device=device)
            sums = (masks_gpu @ (weights_gpu * active[:, None])).round().to(torch.int64).cpu().numpy()
            candidates = np.flatnonzero((sums[:, 0] < parent.count) & (sums[:, 0] >= min_count))
            if not len(candidates):
                continue
            counts = sums[candidates, 0]
            split = 2 + LABEL_INDEX  # One coverage count, then signs and the Tier 1 count.
            worst, mean, short = score(sums[candidates, 1:split], sums[candidates, split:])
            order = np.lexsort((mean, -counts, np.maximum(worst - 1, 0), short))
            # Project choice: keep the best two alternatives at each coverage
            # level per parent so equivalent or redundant cuts cannot crowd out
            # paths with different authority, layout and confidence thresholds.
            picks = set()
            for level in COVERAGES:
                choices = order[counts[order] >= level * len(eligible)]
                picks.update(candidates[choices[:2]])
            for i in sorted(picks):
                point = _point(tuple(sorted((*parent.cuts, i))), sums[i])
                options.append((point, mask & masks[i]))
        options.sort(key=lambda item: item[0].ranking)
        parents = []
        for level in COVERAGES:
            for point, mask in options:
                if point.count < level * len(eligible):
                    continue
                if level not in frontier or point.ranking < frontier[level].ranking:
                    frontier[level] = point
                if point.ranking < best.ranking:
                    best = point
                fingerprint = np.packbits(mask).tobytes()
                if fingerprint not in visited:
                    visited.add(fingerprint)
                    parents.append((point, mask))
                    break
        if not parents:
            break
    # Full coverage is the primary objective for every passing candidate.
    # If no candidate passes, ranking minimizes the worst normalized miss
    # excess among adequately supported candidates.
    selected = apply_cuts(base, [cuts[i] for i in best.cuts])
    check = _point(best.cuts, metric_sums(rows, region_mask(selected, rows)))
    if not np.array_equal(best.hits, check.hits) or not np.array_equal(best.totals, check.totals) or best.count != check.count:
        raise RuntimeError("search and runtime-equivalent threshold checks disagree")
    return selected, baseline, best, frontier


def metric_sums(rows, mask):
    return np.r_[mask.sum(), rows["hits"][mask].sum(0), rows["totals"][mask].sum(0)]


def percentage(n, total):
    return f"{n / total:.2%}" if total else "—"


def quantile(values):
    # Section 11 absolute p95. Undefined truth is NaN. If a prediction is
    # undefined the error is infinite and still contributes to the percentile.
    values = np.sort(values[~np.isnan(values)])
    if not len(values):
        return "—"
    rank = 0.95 * (len(values) - 1)
    if np.isinf(values[int(np.ceil(rank))]):
        return "∞"
    return f"{np.quantile(values, 0.95):.3f}"


def point_rates(point):
    available = point.totals[:LABEL_INDEX] > 0
    signs = point.hits[:LABEL_INDEX][available] / point.totals[:LABEL_INDEX][available]
    return (f"{signs.min():.2%}" if len(signs) else "—",
            percentage(point.hits[LABEL_INDEX], point.totals[LABEL_INDEX]))


def fresh_coverage(builder, region, opts):
    total = np.zeros(len(LAYOUT_FAMILIES), dtype=np.int64)
    accepted = np.zeros_like(total)
    for start in range(0, opts.fresh_count, opts.batch_size):
        raw = builder._raw_batch(sample(min(opts.batch_size, opts.fresh_count - start), opts.fresh_seed,
                                        "global", start=start, payload_mass=opts.payload_mass,
                                        payload_x=opts.payload_x))
        trusted, _ = region.evaluate(raw, builder._predict(raw))
        layout = layout_ids(raw).cpu().numpy()
        total += np.bincount(layout, minlength=len(total))
        accepted += np.bincount(layout[trusted.cpu().numpy()], minlength=len(total))
    return total, accepted


def _write_quality(lines, title, rows, trusted):
    point = _point((), metric_sums(rows, trusted))
    total = len(trusted)
    lines.extend([
        f"### {title}", "",
        f"The selected region retains {point.count:,}/{total:,} designs ({percentage(point.count, total)}). "
        f"The sign and Tier 1 bars with minimum support {'pass' if point.passes else 'fail'} on this partition.", "",
        "| Metric | Matches / points | Agreement | Section 8.4 result |",
        "|---|---:|---:|---|",
    ])
    for i, name in enumerate((*SIGN_NAMES, "Tier 1")):
        hits, count = point.hits[i], point.totals[i]
        bar = LABEL_BAR if i == LABEL_INDEX else SIGN_BAR
        minimum = MIN_LABEL_PAIRS if i == LABEL_INDEX else MIN_SIGN_DESIGNS * N_SPEED
        if not count and len(DERIVED_KEYS) <= i < LABEL_INDEX:
            result = "absent"
        elif count < minimum:
            result = "insufficient support"
        else:
            result = "pass" if hits / count >= bar else "fail"
        lines.append(f"| {name} | {hits:,} / {count:,} | {percentage(hits, count)} | {result} |")
    flap_hits = rows["flap_hits"][trusted].sum()
    flap_total = rows["flap_total"][trusted].sum()
    lines.append(f"| {power_name(FLAP_POWER[0])} (diagnostic) | {flap_hits:,} / {flap_total:,} "
                 f"| {percentage(flap_hits, flap_total)} | reported |")
    known = trusted & rows["truth_known"] & rows["pred_known"]
    confusion = np.bincount(2 * rows["truth_fly"][known].astype(int) + rows["pred_fly"][known],
                            minlength=4).reshape(2, 2)
    errors = rows["np_err"][trusted] * 100  # MAC fraction to percent MAC.
    lines.extend([
        "",
        f"Tier 1 compares {known.sum():,} pairs. {point.count - known.sum():,} retained designs have an "
        f"unevaluated truth or prediction. The confusion matrix is `{confusion.tolist()}` "
        "with truth rows, predicted columns, false then true.",
        "",
        f"Neutral-point absolute p95 is {quantile(errors.ravel())}% MAC "
        f"({np.isfinite(errors).sum():,}/{np.count_nonzero(~np.isnan(errors)):,} finite predictions with defined truth, "
        f"{np.isnan(errors).sum():,} undefined truth points). The Section 11 bar is {NEUTRAL_BAR:.0%} MAC.",
        "",
        "| Truth trim slot | Median matched speed (m/s) | Truth trims | Matched trims | α p95 (°) | Elevator p95 (°) | Elevator pairs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for i in range(rows["trim_match"].shape[1]):
        matched = trusted & rows["trim_match"][:, i]
        elevator = trusted & rows["elevator_match"][:, i]
        speeds = rows["trim_speed"][matched, i]
        middle = f"{np.median(speeds):.2f}" if len(speeds) else "—"
        lines.append(
            f"| {i + 1} | {middle} | {(trusted & rows['truth_trim'][:, i]).sum():,} | {matched.sum():,} "
            f"| {quantile(rows['alpha_err'][matched, i])} | {quantile(rows['delta_err'][elevator, i])} "
            f"| {elevator.sum():,} |"
        )
    lines.extend(["", f"The Section 11 p95 trim bars are {ALPHA_BAR:g}° in α and {ELEVATOR_BAR:g}° in elevator.", ""])


def _write_coverage(lines, rows, fit, audit, trusted, fresh_total, fresh_accepted, trained):
    lines.extend([
        "## Coverage by layout", "",
        "Fresh coverage uses geometrically valid global Sobol proposals. Truth-flyable coverage uses "
        "Section 11 Tier 1 passes on the paired random holdout. The audit column uses the partition reserved "
        "before threshold selection. Truth Tier 1 unevaluated cases are excluded from the flyable denominator.",
        "",
        "| Layout | Trained | Fit trusted / all | Audit trusted / all | Fresh trusted / all | "
        "Fit trusted / truth-flyable | Audit trusted / truth-flyable | Audit truth Tier 1 known |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def fraction(group):
        n, d = (group & trusted).sum(), group.sum()
        return f"{n:,}/{d:,} ({percentage(n, d)})"

    for i, name in enumerate((*LAYOUT_FAMILIES, "All")):
        if name == "All":
            group = np.ones(len(trusted), dtype=bool)
            n, d = fresh_accepted.sum(), fresh_total.sum()
            train_count = sum(trained.values())
        else:
            group = rows["layout"] == i
            n, d = fresh_accepted[i], fresh_total[i]
            train_count = trained.get(name, 0)
        fg, ag = fit & group, audit & group
        flyable = rows["truth_fly"] & rows["truth_known"]
        lines.append(f"| {name} | {train_count:,} | {fraction(fg)} | {fraction(ag)} | "
                     f"{n:,}/{d:,} ({percentage(n, d)}) | {fraction(fg & flyable)} | "
                     f"{fraction(ag & flyable)} | {(ag & rows['truth_known']).sum():,} |")
    lines.append("")
    lines.extend([
        "| Independent audit layout | Trusted designs | Worst applicable sign | Matched / sign points | Tier 1 matches / pairs | Tier 1 agreement |",
        "|---|---:|---|---:|---:|---:|",
    ])
    for i, name in enumerate(LAYOUT_FAMILIES):
        point = _point((), metric_sums(rows, audit & trusted & (rows["layout"] == i)))
        sign_hits, sign_total = point.hits[:LABEL_INDEX], point.totals[:LABEL_INDEX]
        ratios = np.divide(sign_hits, sign_total, out=np.full(len(sign_hits), np.inf), where=sign_total > 0)
        worst = ratios.argmin()
        sign = f"{SIGN_NAMES[worst]} ({ratios[worst]:.2%})" if np.isfinite(ratios[worst]) else "—"
        h, d = point.hits[LABEL_INDEX], point.totals[LABEL_INDEX]
        lines.append(f"| {name} | {point.count:,} | {sign} | {sign_hits[worst]:,} / {sign_total[worst]:,} | "
                     f"{h:,} / {d:,} | {percentage(h, d)} |")
    lines.append("")


def _write_frontier(lines, fitting, baseline, best, frontier):
    lines.extend([
        "## Coverage and accuracy on the fitting partition", "",
        "For each coverage target the table gives the best searched point retaining at least that fraction. "
        "The ranking first prefers adequate support and a passing gate. Among passing candidates it maximizes "
        "coverage. When bars cannot be met, it minimizes the largest miss rate relative to its Section 8.4 "
        "budget at adequate support, then prefers larger coverage. If support itself is inadequate, the "
        "ranking minimizes the support shortfall first. The empirical search uses a finite set of quantile cuts "
        "and a beam across coverage levels.",
        "",
        "| Point | Retained | Coverage | Worst applicable sign | Tier 1 agreement | Tier 1 pairs | All bars and support |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    full = _point((), metric_sums(fitting, np.ones(len(fitting["raw"]), dtype=bool)))
    points = [("Unfiltered held-out data", full), ("Grammar, mission domain, OOD and zero authority floors", baseline),
              ("Selected", best), *((f"At least {level:.0%}", frontier[level]) for level in COVERAGES if level in frontier)]
    for name, point in points:
        worst, tier1 = point_rates(point)
        lines.append(f"| {name} | {point.count:,} | {percentage(point.count, len(fitting['raw']))} | "
                     f"{worst} | {tier1} | {point.totals[LABEL_INDEX]:,} | {'pass' if point.passes else 'fail'} |")
    lines.append("")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", type=Path, required=True, help="O7 run directory (repeatable)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--fresh-count", type=int, default=FRESH_COUNT)
    parser.add_argument("--fresh-seed", type=int, default=FRESH_SEED)
    parser.add_argument("--payload-mass", type=float, default=0.0, help="fresh mission payload in kg (§3.1)")
    parser.add_argument("--payload-x", type=float, default=0.0, help="fresh mission station in m (§3.1)")
    parser.add_argument("--output", type=Path, default=Path("data/bulk1/trust_region.json"))
    parser.add_argument("--report", type=Path, default=REPORTS / "production_v2" / "trust_region.md")
    parser.add_argument("--repo-json", type=Path, help="optional additional copy alongside the report")
    opts = parser.parse_args(argv)
    if opts.batch_size < 1 or min(opts.fresh_count, opts.fresh_seed) < 0:
        parser.error("batch size must be positive and fresh count and seed must be nonnegative")
    started = perf_counter()
    lines = report_header("RL trust region", MODULE)
    builder = DeckBuilder(opts.checkpoint, device=opts.device)
    ensemble = builder.ensemble
    if ensemble.split_policy != "all-layouts" or not ensemble.split_layout_counts:
        parser.error("--checkpoint must be trained with --split-policy all-layouts")
    trained = ensemble.split_layout_counts["train"]
    allowed = tuple(family for family in LAYOUT_FAMILIES if trained.get(family, 0))
    data = load_data(opts.data, split_policy=ensemble.split_policy)
    verify_holdouts(data, ensemble.held_out)
    if set(data.hashes[data.split["val"]]) != set(ensemble.held_out["val"]):
        raise ValueError("current validation hashes differ from the frozen checkpoint")
    indices = data.split["test_random"]
    hashes = data.hashes[indices]
    if not len(indices):
        raise ValueError("checkpoint has no random held-out calibration designs")
    with torch.no_grad():
        rows = observe(builder, data, indices, opts.batch_size)
        del data
        fit, audit = fit_audit_masks(hashes, rows["layout"])
        if not fit.any() or not audit.any():
            raise ValueError("the random holdout cannot supply both a fitting and audit partition")
        fitting = {key: val[fit] for key, val in rows.items()}
        base = base_region(fitting, allowed)
        selected, baseline, best, frontier = search(fitting, base, device=builder.device)
        trusted = region_mask(selected, rows)
        audit_point = _point((), metric_sums(rows, audit & trusted))
        print(f"selected region retains {best.count}/{fit.sum()} fitting and "
              f"{audit_point.count}/{audit.sum()} audit rows", flush=True)
        fresh_total, fresh_accepted = fresh_coverage(builder, selected, opts)

    digest = checkpoint_digest(opts.checkpoint)
    selected = replace(selected, checkpoint_sha256=digest, calibration={
        "source": "plan-aerodeck.md §8.4 and §11 / O5; frozen test_random, disjoint fit and audit",
        "fit_count": int(fit.sum()), "fit_trusted": best.count, "fit_bars_met": bool(best.passes),
        "audit_count": int(audit.sum()), "audit_trusted": audit_point.count,
        "audit_bars_met": bool(audit_point.passes),
        "fresh_seed": opts.fresh_seed, "fresh_count": int(fresh_total.sum()),
        "fresh_trusted": int(fresh_accepted.sum()),
    })
    selected.to_json(opts.output)
    if opts.repo_json is not None:
        selected.to_json(opts.repo_json)

    lines.extend([
        f"Checkpoint SHA-256 `{digest}`. Training source SHA-256 "
        f"`{ensemble.provenance.get('code_sha256', 'unavailable')}`.",
        "",
        f"Calibration used the checkpoint’s {len(hashes):,} frozen `test_random` designs. "
        f"The fitting partition has {fit.sum():,} designs. The independent audit has {audit.sum():,}. "
        "Existing random train/validation/test hash buckets were preserved. Former canard and corner holdouts "
        "entered the same 80/10/10 hash split. The validation partition was used during training, including "
        "to calibrate the checkpoint’s ensemble OOD flag.",
        "",
    ])
    if best.passes and audit_point.passes:
        lines.extend(["**The selected operating point meets the Section 8.4 sign and Tier 1 bars on both partitions.**", ""])
    elif best.passes:
        lines.extend(["**The selected point meets the bars in fitting and misses them or lacks support in the independent audit.**", ""])
    else:
        lines.extend(["**No searched point met the bars at the specified support. The JSON records the best "
                      "observed fitting trade-off for diagnostics.**", ""])
    lines.extend([
        f"The sign bar is {SIGN_BAR:.0%} per derivative and applicable control-response coefficient. "
        f"The Tier 1 agreement bar is {LABEL_BAR:.0%}. Project-choice support requires {MIN_SIGN_DESIGNS} "
        f"designs per applicable sign and {MIN_LABEL_PAIRS} paired Tier 1 decisions. This excludes one-off results. "
        "An absent channel is outside its sign denominator. Stability signs and control-power signs are "
        "evaluated separately at the three A.2 speed knots, with the Section 11 acceptance derivative convention "
        "near neutral angles and controls. Tier 1 uses the full-envelope acceptance label and nonlinear step "
        "test. Trim compares each predicted solution at the truth deck’s corresponding speed.",
        "",
        "The Section 8.4 search targets the A.3 primary pitch, roll and yaw responses, including both axes of "
        "second-surface antisymmetric control. The inboard flap's pitching moment is a diagnostic. "
        "This report covers the Section 8.4 sign and label selection, with NP and trim assessed separately.",
        "",
        "## Selected thresholds", "",
        f"Allowed trained layouts are {', '.join(selected.allowed_layouts)}.",
        f"Normalized whole-deck spread must be ≤ {selected.max_spread:.8g}. The checkpoint OOD flag must be "
        f"false. It uses distance ≤ {ensemble.distance_threshold.item():.8g} and spread ≤ "
        f"{ensemble.spread_threshold.item():.8g}.",
        "",
        "Each present pitch or yaw response must exceed its floor in absolute coefficient power per unit "
        "normalized deflection at every A.2 speed.",
        "",
        "| Response | Floor |", "|---|---:|",
        *(f"| {power_name(pair)} | {floor:.8g} |" for pair, floor in zip(AUTHORITY_POWERS, selected.authority_floors)),
        "",
        "The table shows calibrated changes to the inclusive raw design box. The JSON contains all raw "
        "bounds, and unchanged limits use the sources in the grammar. The mission bounds come from "
        "observed fitting inputs under Section 3.1.",
        "",
        "| Raw field | Lower | Upper | Unit |", "|---|---:|---:|---|",
    ])
    for variable, (lo, hi), default in zip(DESIGN_SPEC, selected.bounds, GRAMMAR_BOX):
        if (lo, hi) != default:
            lines.append(f"| {variable.name} | {lo:.8g} | {hi:.8g} | {variable.unit} |")
    lines.append("")
    _write_frontier(lines, fitting, baseline, best, frontier)
    lines.extend(["## Accuracy inside the selected region", ""])
    _write_quality(lines, "Threshold fitting", fitting, trusted[fit])
    _write_quality(lines, "Independent audit", {key: val[audit] for key, val in rows.items()}, trusted[audit])
    _write_coverage(lines, rows, fit, audit, trusted, fresh_total, fresh_accepted, trained)
    lines.extend([
        f"Fresh count {opts.fresh_count:,}, Sobol seed {opts.fresh_seed}, payload {opts.payload_mass:g} kg "
        f"at station {opts.payload_x:g} m. Calibration and fresh inference took {perf_counter() - started:.1f} s.",
        "",
    ])
    write_report(opts.report, lines)


if __name__ == "__main__":
    main()
