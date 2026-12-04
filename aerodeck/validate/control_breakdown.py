"""Break down acceptance control-power sign misses on the random and canard holdouts."""

import argparse
from hashlib import file_digest, sha256
import os
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from aerodeck import schema
from aerodeck.grammar import FIELD_INDEX, aero_features, channel_mask
from aerodeck.grammar.geometry import FIN_TAPER, reference_values
from aerodeck.surrogate import load_ensemble
from aerodeck.surrogate.data import load_data, verify_holdouts
from aerodeck.surrogate.loss import ATTACHED, DELTA_DX, derived
from aerodeck.surrogate.model import DELTA_ZERO
from aerodeck.surrogate.train import batches
from .reporting import REPORTS, write_report

SPLITS = ("test_random", "test_canard")
PAIRS = (("vertical", "Cn"), ("second_sym", "Cm"), ("vertical", "CY"))
CHANNELS = tuple(schema.CHANNELS.index(channel) for channel, _ in PAIRS)
COEFFS = tuple(schema.COEFFS.index(coefficient) for _, coefficient in PAIRS)
# User-requested 10% cutoff. Project choices: half, one and twice the
# median show how the error continues to change through the main distribution.
MAGNITUDE_CUTS = (0.1, 0.5, 1, 2)
# Project choice: quartiles show distribution tails with comparable coverage.
QUARTILES = (0.25, 0.5, 0.75)


def power_at_zero_and_knots(tables):
    """Return [design, pair, alpha, speed], with acceptance alpha zero first."""
    nominal = derived(tables)["power"][:, CHANNELS, COEFFS]
    response = tables["controls"][:, CHANNELS, COEFFS]
    at_knots = (response[:, :, DELTA_ZERO + 1] - response[:, :, DELTA_ZERO - 1]) / (2 * DELTA_DX)
    return torch.cat((nominal.unsqueeze(2), at_knots), dim=2)


@torch.inference_mode()
def collect(data, ensemble, indices, device, batch_size):
    parts = {key: [] for key in ("truth", "pred", "miss", "present", "ood", "spread")}
    for idx in batches(indices, batch_size):
        target = data.to_batch(idx, device)
        raw = torch.from_numpy(data.data["raw"][idx]).to(device)
        # DeckBuilder.build calls the same ensemble with exact grammar mask
        # and reference geometry. Acceptance scores its unmodified aero tables.
        refs = torch.stack(reference_values(raw), -1)
        fitted = ensemble(aero_features(raw), channel_mask(raw), refs, table_std=False)
        truth, pred = (power_at_zero_and_knots(tables) for tables in (target, fitted))
        # Same tensor sign comparison and truth-channel mask as Scores.aero.
        parts["truth"].append(truth.cpu().numpy())
        parts["pred"].append(pred.cpu().numpy())
        parts["miss"].append((pred.sign() != truth.sign()).cpu().numpy())
        parts["present"].append(target["mask"][:, CHANNELS].cpu().numpy())
        for key in ("ood", "spread"):
            parts[key].append(fitted[key].cpu().numpy())
    return {key: np.concatenate(values) for key, values in parts.items()}


def geometry_columns(raw, present):
    def field(name):
        return raw[:, FIELD_INDEX[name]].astype(float)

    count = field("fin_count")
    has_fin = count > 0
    wingtip = field("fin_mount") == 1
    area, span, _, x_ref = reference_values(raw.astype(float))
    fin_area = field("fin_area")
    fin_area_each = fin_area / np.where(has_fin, count, 1)
    # Same trapezoid and mounting stations as grammar.geometry._fin_surfaces.
    fin_span = np.sqrt(fin_area_each * field("fin_ar"))
    fin_root = np.divide(2 * fin_area_each, fin_span * (1 + FIN_TAPER),
                         out=np.zeros_like(fin_span), where=has_fin)
    wingtip_te = (field("wing_x") + span / 2 * np.tan(np.deg2rad(field("wing_sweep")))
                  + field("wing_root_chord") * field("wing_taper"))
    fin_le = np.where(wingtip, wingtip_te, field("fus_length")) - fin_root
    # Area centroid of a linearly tapered planform, evaluated on the
    # quarter-chord line. Positive arm is aft of the deck reference (A.4).
    station = (1 + 2 * FIN_TAPER) / (3 * (1 + FIN_TAPER))
    chord = fin_root * (1 + (FIN_TAPER - 1) * station)
    fin_qc = fin_le + station * fin_span * np.tan(np.deg2rad(field("fin_sweep"))) + chord / 4
    arm = fin_qc + x_ref
    rudder_span = field("vertical_end") - field("vertical_start")
    return {
        "Fin count": count.astype(int),
        "Fin mount": np.where(has_fin, np.where(wingtip, "wingtips", "fuselage aft"), "no fins"),
        "Fin cant (degrees)": np.where(has_fin, field("fin_cant"), np.nan),
        "Fin / wing area": np.where(has_fin, fin_area / area, np.nan),
        # Project choice: use signed fin arm about the A.4 reference and
        # raw fin area for a vertical-tail-volume proxy independent of CG.
        "Signed fin volume proxy": np.where(has_fin, fin_area * arm / (area * span), np.nan),
        "Rudder chord fraction": np.where(present, field("vertical_chord"), np.nan),
        "Rudder span fraction": np.where(present, rudder_span, np.nan),
        "Rudder span per fin (m)": np.where(present, rudder_span * fin_span, np.nan),
    }


def numeric_bins(values, edges):
    """Yield exhaustive, disjoint right-closed bins and a missing bin."""
    finite = np.isfinite(values)
    edges = np.unique(edges)
    for lo, hi in zip(np.r_[-np.inf, edges], np.r_[edges, np.inf]):
        lower = f"> {lo:.5g}" if np.isfinite(lo) else ""
        upper = f"≤ {hi:.5g}" if np.isfinite(hi) else ""
        yield " and ".join(filter(None, (lower, upper))) or "all finite", finite & (values > lo) & (values <= hi)
    if not finite.all():
        yield "not applicable / missing", ~finite


def count_rows(miss, present, selection=True):
    eligible = present[:, None] & np.broadcast_to(selection, miss.shape)
    return int((miss & eligible).sum()), int(eligible.sum())


def rate_cell(missed, total):
    return f"{missed:,}/{total:,} ({missed / total:.2%})" if total else "—"


def cohort_lines(lines, miss, present, dimension, bins):
    for label, use in bins:
        cells = [rate_cell(*count_rows(miss[:, pair], present[:, pair], use)) for pair in range(2)]
        lines.append(f"| {dimension} | {label} | {' | '.join(cells)} |")


def magnitude_bins(magnitude, median):
    lo = 0
    # Preserve the user's strict > cutoff and use a single zero-power bin
    # when a cohort median is exactly zero.
    for i, hi in enumerate(MAGNITUDE_CUTS if median > 0 else MAGNITUDE_CUTS[:1]):
        upper = magnitude <= hi * median
        yield f"≤ {hi:g}×" if not i else f"> {lo:g}× to {hi:g}×", upper if not i else upper & (magnitude > lo * median)
        lo = hi
    yield f"> {lo:g}×", magnitude > lo * median


def overview(lines, groups):
    lines += ["## Acceptance and meaningful-power agreement", "",
              "| Split | Power | Designs with control | Matched / points | Designs with ≥1 miss | "
              "Point median | Agreement above point cutoff | Design median | "
              "Retained designs | Agreement on retained designs |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split, result in groups.items():
        present = result["present"]
        misses = result["miss"][:, :, 0]
        amplitude = np.abs(result["truth"][:, :, 0])
        medians = np.array([np.median(amplitude[present[:, p], p]) if present[:, p].any() else np.nan
                            for p in range(len(PAIRS))])
        meaningful = amplitude > MAGNITUDE_CUTS[0] * medians[None, :, None]
        result.update(medians=medians, meaningful=meaningful)
        for p, (channel, coefficient) in enumerate(PAIRS[:2]):
            per_design = np.median(amplitude[:, p], axis=-1)
            typical = np.median(per_design[present[:, p]]) if present[:, p].any() else np.nan
            strong_design = per_design > MAGNITUDE_CUTS[0] * typical
            missed, total = count_rows(misses[:, p], present[:, p])
            big_missed, big_total = count_rows(misses[:, p], present[:, p], meaningful[:, p])
            design_missed, design_total = count_rows(misses[:, p], present[:, p], strong_design[:, None])
            any_miss = (present[:, p] & misses[:, p].any(axis=-1)).sum()
            lines.append(f"| {split} | {channel}/{coefficient} | {present[:, p].sum():,} | "
                         f"{rate_cell(total - missed, total)} | {any_miss:,} | "
                         f"{medians[p]:.5g} | {rate_cell(big_total - big_missed, big_total)} | "
                         f"{typical:.5g} | {(strong_design & present[:, p]).sum():,} | "
                         f"{rate_cell(design_total - design_missed, design_total)} |")
    lines.append("")


def findings(lines, groups):
    lines += ["## Where the yaw signs diverge", ""]
    for split, result in groups.items():
        present = result["present"][:, 0]
        miss = result["miss"][:, 0, 0]
        meaningful = result["meaningful"][:, 0]
        mounts = result["geometry"]["Fin mount"]
        volume = result["geometry"]["Signed fin volume proxy"]
        ood = result["ood"]
        missed, _ = count_rows(miss, present)
        weak_missed, weak_total = count_rows(miss, present, ~meaningful)
        side_agreements = int((miss & present[:, None] & ~result["miss"][:, 2, 0]).sum())
        lines += [f"### {split}", ""]
        if not missed:
            lines += ["No yaw sign misses in the evaluated cohort.", ""]
            continue
        lines += [
            f"- Weak yaw power accounts for {rate_cell(weak_missed, missed)} of yaw misses. "
            f"Its miss rate is {rate_cell(weak_missed, weak_total)}. "
            f"Above the cutoff the miss rate is {rate_cell(*count_rows(miss, present, meaningful))}.",
            f"- The rudder CY sign agrees on {rate_cell(side_agreements, missed)} of the yaw misses. "
            f"Among meaningful points, aft fins miss "
            f"{rate_cell(*count_rows(miss, present, meaningful & (mounts == 'fuselage aft')[:, None]))} "
            f"and wingtip fins miss {rate_cell(*count_rows(miss, present, meaningful & (mounts == 'wingtips')[:, None]))}. "
            f"The miss rates for nonpositive and positive fin volume proxies are "
            f"{rate_cell(*count_rows(miss, present, meaningful & (volume <= 0)[:, None]))} and "
            f"{rate_cell(*count_rows(miss, present, meaningful & (volume > 0)[:, None]))}, respectively.",
            f"- Among meaningful points, OOD-flagged designs miss "
            f"{rate_cell(*count_rows(miss, present, meaningful & ood[:, None]))} "
            f"and unflagged designs miss {rate_cell(*count_rows(miss, present, meaningful & ~ood[:, None]))}.",
            "",
        ]


def describe(lines, groups):
    overview(lines, groups)
    findings(lines, groups)
    dimensions = next(iter(groups.values()))["geometry"]
    # Pool one value per held-out design, so both control pairs and both
    # splits use the same geometry and spread boundaries.
    edges = {}
    for name in (*dimensions, "Ensemble spread"):
        values = np.concatenate([group["geometry"][name] if name in dimensions else group["spread"]
                                 for group in groups.values()])
        if values.dtype.kind == "f":
            values = values[np.isfinite(values)]
            edges[name] = np.quantile(values, QUARTILES) if len(values) else []
    # A reference-station crossing changes the sign of this geometric arm.
    edges["Signed fin volume proxy"] = np.r_[edges["Signed fin volume proxy"], 0]
    for split, result in groups.items():
        miss, present = result["miss"], result["present"]
        geometry = result["geometry"]
        lines += [f"## {split}", "", f"{len(present):,} designs.", "",
                  "### At α = 0°", "",
                  "| Dimension | Bin | vertical/Cn misses | second_sym/Cm misses |",
                  "|---|---|---:|---:|"]
        columns = {
            "Layout": result["layout"],
            **geometry,
            "Ensemble OOD flag": result["ood"],
            "Ensemble spread": result["spread"],
        }
        for name, values in columns.items():
            if name in edges:
                bins = numeric_bins(values, edges[name])
            else:
                bins = ((str(value), values == value) for value in np.unique(values))
            cohort_lines(lines, miss[:, :, 0], present, name, ((label, mask[:, None]) for label, mask in bins))
        for j, speed in enumerate(schema.V_MS):
            cells = [rate_cell(*count_rows(miss[:, p, 0, j:j + 1], present[:, p])) for p in range(2)]
            lines.append(f"| Speed | {speed:g} m/s | {' | '.join(cells)} |")
        for p, (channel, coefficient) in enumerate(PAIRS[:2]):
            power = result["truth"][:, p, 0]
            for sign, mask in (("negative", power < 0), ("zero", power == 0), ("positive", power > 0)):
                cells = ["—", "—"]
                cells[p] = rate_cell(*count_rows(miss[:, p, 0], present[:, p], mask))
                lines.append(f"| Truth sign, {channel}/{coefficient} | {sign} | {' | '.join(cells)} |")
            for label, mask in magnitude_bins(np.abs(power), result["medians"][p]):
                cells = ["—", "—"]
                cells[p] = rate_cell(*count_rows(miss[:, p, 0], present[:, p], mask))
                lines.append(f"| Truth magnitude, {channel}/{coefficient} | {label} median | {' | '.join(cells)} |")
        lines += ["", "### Alpha by speed", "",
                  "| Alpha (degrees) | Region | " + " | ".join(f"vertical/Cn {v:g} m/s" for v in schema.V_MS)
                  + " | " + " | ".join(f"second_sym/Cm {v:g} m/s" for v in schema.V_MS) + " |",
                  "|---:|---|" + "---:|" * (2 * len(schema.V_MS))]
        for i, alpha in enumerate(np.r_[0, schema.ALPHA_DEG]):
            region = "acceptance" if not i else ("attached" if ATTACHED[i - 1] else "post-stall grid")
            cells = [rate_cell(*count_rows(miss[:, p, i, j:j + 1], present[:, p]))
                     for p in range(2) for j in range(len(schema.V_MS))]
            lines.append(f"| {alpha:g} | {region} | {' | '.join(cells)} |")
        lines += ["", "### Largest truth powers with a sign miss at α = 0°", "",
                  "| Power | Design hash | Speed (m/s) | Truth | Prediction |",
                  "|---|---|---:|---:|---:|"]
        for p, (channel, coefficient) in enumerate(PAIRS[:2]):
            truth = result["truth"][:, p, 0]
            prediction = result["pred"][:, p, 0]
            cases = np.argwhere(miss[:, p, 0] & present[:, p, None])
            ranking = np.argsort(-np.abs(truth[tuple(cases.T)]), kind="stable")
            # Project choice: three examples per power keep the report compact.
            for row, speed in cases[ranking[:3]]:
                lines.append(f"| {channel}/{coefficient} | `{result['hash'][row]}` | {schema.V_MS[speed]:g} | "
                             f"{truth[row, speed]:.6g} | {prediction[row, speed]:.6g} |")
        lines.append("")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    # Match the acceptance CLI's batch size for the same inference kernels.
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="cap designs per split for a smoke run")
    parser.add_argument("--output", type=Path, default=REPORTS / "production_v2" / "control_sign_breakdown.md")
    opts = parser.parse_args(argv)
    if opts.batch_size <= 0 or (opts.limit is not None and opts.limit <= 0):
        parser.error("batch size and limit must be positive")
    print("Loading corpus and checkpoint", file=sys.stderr, flush=True)
    device = torch.device(opts.device)
    dataset = load_data(opts.data)
    ensemble = load_ensemble(opts.checkpoint, device=device)
    verify_holdouts(dataset, ensemble.held_out)
    with opts.checkpoint.open("rb") as checkpoint_file:
        checkpoint_sha = file_digest(checkpoint_file, "sha256").hexdigest()
    command = shlex.join((sys.executable, "-m", __spec__.name, *(sys.argv[1:] if argv is None else argv)))
    base = os.environ.get("AERODECK_GIT_COMMIT", "unavailable in this checkout")
    lines = ["# Control-power sign breakdown", "",
             f"Analysis base commit `{base}`.",
             f"Analysis module SHA-256 `{sha256(Path(__file__).read_bytes()).hexdigest()}`.",
             f"Checkpoint base commit `{ensemble.provenance.get('commit', 'unavailable')}`.",
             f"Checkpoint SHA-256 `{checkpoint_sha}`.", "",
             f"`{command}`", "",
             "Acceptance calls `surrogate.loss.derived` at interpolated α = 0°. "
             "Its centered difference uses the first nonzero ± normalized deflection knots at β = 0. "
             "Each present truth channel contributes one sign comparison per A.2 table speed. "
             "Power is per unit normalized deflection. A.2 alpha knots use the same deflection secant directly.",
             "All cutoffs use 10% of a median absolute truth power within each split and channel at α = 0°. "
             "The point cutoff pools eligible design-speed points. For the design cutoff, take each design's "
             "median over its speeds first. Designs strictly above 10% of the resulting cohort median contribute "
             "all speeds to the design-filtered agreement. "
             "The breakdown cells show misses / eligible points and miss rate. The overview shows matches.",
             "Geometry and spread cuts use pooled design quartiles. Fin area sums all fins. "
             "Rudder span is the fraction of fin span covered. The signed fin volume proxy uses total fin area "
             "times the aft arm from the geometric reference to the area-weighted fin quarter-chord, divided by "
             "wing area × span. The ensemble OOD flag and spread are the checkpoint's whole-deck outputs.",
             "The cuts overlap across dimensions. These associations do not identify causes on their own.",
             f"Corpus has {len(dataset.hashes):,} finite unique designs. Design limit per split = {opts.limit}.", ""]
    groups = {}
    for split in SPLITS:
        idx = dataset.split[split]
        idx = idx[np.argsort(dataset.hashes[idx])][:opts.limit]
        print(f"Scoring {split}: {len(idx):,} designs", file=sys.stderr, flush=True)
        if not len(idx):
            lines += [f"{split} contains no eligible designs.", ""]
            continue
        result = collect(dataset, ensemble, idx, device, opts.batch_size)
        result["hash"] = dataset.hashes[idx]
        result["layout"] = dataset.layouts[idx]
        result["geometry"] = geometry_columns(dataset.data["raw"][idx], result["present"][:, 0])
        groups[split] = result
    if groups:
        describe(lines, groups)
    write_report(opts.output, lines)


if __name__ == "__main__":
    main()
