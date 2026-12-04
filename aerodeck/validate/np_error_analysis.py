"""Audit the O5 neutral-point tail and compare truth-only diagnostic cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import multiprocessing
import os
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from aerodeck import schema
from aerodeck.grammar import FIELD_INDEX, aero_features, channel_mask
from aerodeck.grammar.geometry import _fin_surfaces, _lifting_surfaces, reference_values
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.trim import trim
from aerodeck.surrogate import load_ensemble
from aerodeck.surrogate.data import TESTS, load_data, verify_holdouts
from aerodeck.surrogate.loss import ATTACHED, alpha_slopes
from aerodeck.surrogate.model import ALPHA_ZERO_RIGHT
from aerodeck.surrogate.train import batches
from aerodeck.validate.acceptance import NEUTRAL_BAR, Scores
from aerodeck.validate.reporting import write_report

CL = schema.COEFFS.index("CL")
CM = schema.COEFFS.index("Cm")
SECANT = schema.ALPHA_DEG[ALPHA_ZERO_RIGHT - 1:ALPHA_ZERO_RIGHT + 1]
# Project choice: highlight the range where the absolute ratio sensitivity
# to one unit of pitch slope reaches or exceeds one chord.
WEAK_LIFT = 1.0
# Project choice: resolve a local derivative with a step two orders of
# magnitude smaller than an A.2 cell. Halving the step checks convergence.
LOCAL_STEP_DEG = np.diff(SECANT).item() / 100
# Project choice: paired resampling by whole design preserves dependence
# across speeds. This estimates finite-cohort noise for fixed checkpoints.
BOOTSTRAP_DRAWS = 512
BOOTSTRAP_SEED = 0
# Project choice: modest chunks amortize process overhead while keeping
# workers balanced across designs with different numbers of surfaces.
REGEN_CHUNK_SIZE = 4


def neutral_chords(slopes):
    lift, pitch = slopes.transpose(1, 0, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pitch * (1 / lift)


def neutral_error(truth, prediction):
    """Same missing-point policy as acceptance.Scores.aero."""
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(truth),
                        np.where(np.isfinite(prediction), abs(prediction - truth), np.inf),
                        np.nan)


def percentile(data, fraction=0.95):
    """Linear percentile with infinite errors retained and undefined truth omitted."""
    values = np.sort(data[~np.isnan(data)])
    if not values.size:
        return np.nan
    rank = fraction * (len(values) - 1)
    lo, hi = values[int(np.floor(rank))], values[int(np.ceil(rank))]
    if lo == hi or not np.isfinite(hi):
        return hi
    return lo + (rank % 1) * (hi - lo)


def paired_p95_delta(baseline, candidate):
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    def delta(rows):
        return percentile(candidate[rows]) - percentile(baseline[rows])

    estimates = [delta(rng.integers(len(baseline), size=len(baseline))) for _ in range(BOOTSTRAP_DRAWS)]
    return delta(slice(None)), percentile(np.asarray(estimates), .025), percentile(np.asarray(estimates), .975)


def planform_limits(raw):
    """Nose-to-tail bounds of the fuselage and projected surface chords."""
    result = []
    for row in raw:
        design = dict(zip(FIELD_INDEX, row))
        main, second = _lifting_surfaces(row)
        stations = [0, design["fus_length"]]
        for geometry in (main, second, *_fin_surfaces(design, main)):
            if geometry is not None:
                root, tip, root_chord, tip_chord, *_ = geometry
                stations.extend((root[0], tip[0], root[0] + root_chord, tip[0] + tip_chord))
        result.append((min(stations), max(stations)))
    return np.asarray(result)


def shard_metadata(directory, hashes):
    import pyarrow.parquet as pq

    names = ("hash", "phase", "shard", "code_hash", "sanity_pass")
    cols = pq.read_table(directory / "index.parquet", columns=list(names)).to_pydict()
    index = {design_hash: i for i, design_hash in enumerate(cols["hash"])}
    rows = np.asarray([index[design_hash] for design_hash in hashes])
    by_shard = {name: (directory / name).is_symlink() for name in set(cols["shard"])}
    # dataset.stage links native shards and materializes promoted inbox shards.
    # A regular file in an unstaged run is not evidence of fp16 transfer.
    staged = any(by_shard.values())
    source = np.array(["native link" if by_shard[name] else
                       ("staged regular file" if staged else "unclassified regular file")
                       for name in cols["shard"]])[rows]
    return source, *(np.asarray(cols[name])[rows] for name in ("phase", "code_hash", "sanity_pass"))


@torch.inference_mode()
def collect(dataset, indices, ensembles, device, batch_size, *, truth_trim):
    scores = [Scores() for _ in ensembles]
    builder = DeckBuilder(None, device=device) if truth_trim else None
    truth_slopes, trim_ok, balance_ok, cg = [], [], [], []
    predictions = [[] for _ in ensembles]
    for batch in batches(indices, batch_size):
        truth = dataset.to_batch(batch, device)
        raw = torch.from_numpy(dataset.data["raw"][batch]).to(device)
        features = aero_features(raw)
        refs = torch.stack(reference_values(raw), -1)
        mask = channel_mask(raw)
        truth_slopes.append(alpha_slopes(truth["static"])[:, (CL, CM)].cpu().numpy())
        for ensemble, pred_slopes, score in zip(ensembles, predictions, scores):
            prediction = ensemble(features, mask, refs, uncertainty=False)
            score.aero(prediction, truth)
            pred_slopes.append(alpha_slopes(prediction["static"])[:, (CL, CM)].cpu().numpy())
        if builder is not None:
            deck = builder.build_from_tables(raw, truth, derive_quantities=False)
            speeds = raw.new_tensor(schema.V_MS).expand(len(raw), -1)
            result = trim(deck, speeds)
            limits = schema.ALPHA_RAD[ATTACHED]
            attached = (result.alpha >= limits[0]) & (result.alpha <= limits[-1])
            trim_ok.append((result.ok & attached & deck.validity["within_mtow"][:, None]).cpu().numpy())
            balance_ok.append(deck.balance_ok.cpu().numpy())
            cg.append(deck.cg[:, 0].cpu().numpy())
    runtime = tuple(np.concatenate(parts) for parts in (trim_ok, balance_ok, cg)) if truth_trim else None
    return np.concatenate(truth_slopes), [np.concatenate(parts) for parts in predictions], scores, runtime


def _fresh_polar(raw):
    """Recompute only the neutral polar, using the same solver as the truth generator."""
    from aerodeck.grammar import build_airplane
    from aerodeck.truth.generator import _case

    h = LOCAL_STEP_DEG
    angles = np.concatenate((SECANT, [-h, h, -h / 2, h / 2]))
    alpha, speed = np.meshgrid(angles, schema.V_MS, indexing="ij")
    solution = _case(build_airplane(raw), alpha.ravel(), speed.ravel()).run()
    # Coefficient storage precision follows A.4 for the secant. Local slopes
    # retain the solver precision when isolating angle-grid effects.
    values = np.stack([np.asarray(solution[name]).reshape(alpha.shape) for name in ("CL", "Cm")])
    grid_values = values[:, :len(SECANT)].astype(np.float32)
    grid_angle = np.deg2rad(np.diff(SECANT).item())
    secant = (grid_values[:, 1] - grid_values[:, 0]) / grid_angle
    half = grid_values.astype(np.float16).astype(np.float32)
    quantized = (half[:, 1] - half[:, 0]) / grid_angle
    local = (values[:, 3] - values[:, 2]) / np.deg2rad(2 * h)
    smaller = (values[:, 5] - values[:, 4]) / np.deg2rad(h)
    return secant, quantized, local, smaller


def _regeneration_table(lines, raw, stored, prediction, source, tail, workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        fresh = np.stack(list(pool.map(_fresh_polar, raw, chunksize=REGEN_CHUNK_SIZE)))
    secant, quantized, local, smaller = (neutral_chords(fresh[:, i]) for i in range(fresh.shape[1]))
    lines += ["### Fresh truth", "",
              f"All {len(raw):,} random-holdout designs were regenerated with neutral controls and β = 0. "
              f"The direct α = 0 derivative uses a centered ±{LOCAL_STEP_DEG:g}° difference. "
              "The fp16 check casts the same freshly computed coefficients to half and promotes them before "
              "taking slopes. It isolates quantization with system, design and angle held fixed.", "",
              "| Paired absolute difference | Finite / total | p50 (% MAC) | p95 (% MAC) |",
              "|---|---:|---:|---:|"]
    comparisons = [
        ("Fresh fp32 secant vs staged native target", stored, secant, source[:, None] == "native link"),
        ("Fresh fp16 secant vs staged regular target", stored, quantized, source[:, None] == "staged regular file"),
        ("Controlled fp16 round-trip vs fresh fp32 secant", secant, quantized, True),
        ("Controlled fp16 round-trip, original top 5%", secant, quantized, tail),
        ("Direct α = 0 vs fresh fp32 secant", secant, local, True),
        ("Direct α = 0 vs fresh fp32 secant, original top 5%", secant, local, tail),
        ("Direct α = 0 step-halving check", smaller, local, True),
        ("Unchanged model vs direct α = 0 truth", local, prediction, True),
    ]
    for label, truth, other, mask in comparisons:
        error = neutral_error(truth, other)[np.broadcast_to(mask, stored.shape)]
        lines.append(f"| {label} | {np.isfinite(error).sum():,}/{error.size:,} | "
                     f"{100 * percentile(error, .5):.3f} | {100 * percentile(error):.3f} |")
    lines.append("")


def _group_table(lines, error, tail, groups):
    lines += ["| Cohort | Defined points | Tail points | Share of tail | p95 (% MAC) | > 2% MAC |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, mask in groups:
        include = np.broadcast_to(mask, error.shape) & ~np.isnan(error)
        values = error[include]
        failed = np.mean(values > NEUTRAL_BAR) if len(values) else np.nan
        count = int(tail[include].sum())
        share = count / tail.sum() if tail.any() else np.nan
        lines.append(f"| {name} | {len(values):,} | {count:,} | {share:.1%} | "
                     f"{100 * percentile(values):.3f} | {failed:.1%} |")
    lines.append("")


def _diagnostic(lines, raw, refs, hashes, layouts, source, phase, code_hash, sane,
                truth_slopes, pred_slopes, runtime, regenerate_workers):
    truth, prediction = neutral_chords(truth_slopes), neutral_chords(pred_slopes)
    error = neutral_error(truth, prediction)
    tail = ~np.isnan(error) & (error >= percentile(error))
    lift, pitch = truth_slopes.transpose(1, 0, 2)
    pred_lift, pred_pitch = pred_slopes.transpose(1, 0, 2)
    chord, x_ref = refs[:, 2:4].T[:, :, None]
    stations = -(x_ref + chord * truth)
    front, aft = planform_limits(raw).T[:, :, None]
    out = np.maximum(front - stations, stations - aft)
    fuselage = raw[:, FIELD_INDEX["fus_length"], None]
    target_margin = raw[:, FIELD_INDEX["static_margin"], None]
    lines += ["## Random-holdout tail", "",
              f"{int(tail.sum()):,} points on {int(tail.any(axis=1).sum()):,} distinct designs "
              f"are at or above the pooled baseline p95. Layouts and groups below overlap where indicated.",
              "The airframe bound is the projected fuselage and root/tip planform chord envelope. "
              "The 1-MAC outside category and empirical bottom-decile MAC are descriptive project choices. "
              "The near-neutral static-margin cut uses the scale of the O5 error bar as a project choice.", ""]
    groups = [(f"Layout {name}", layouts[:, None] == name) for name in np.unique(layouts)]
    for transport, study, code in sorted(set(zip(source, phase, code_hash))):
        label = f"{transport}, {study}, `{code[:12]}`"
        groups.append((label, ((source == transport) & (phase == study) & (code_hash == code))[:, None]))
    chord_decile = float(np.quantile(chord, .1))
    groups += [(f"{speed:g} m/s", schema.V_MS[None] == speed) for speed in schema.V_MS]
    groups += [
        ("Truth CLα ≤ 0", lift <= 0),
        (f"Absolute truth CLα ≤ {WEAK_LIFT:g}/rad", abs(lift) <= WEAK_LIFT),
        (f"Absolute predicted CLα ≤ {WEAK_LIFT:g}/rad", abs(pred_lift) <= WEAK_LIFT),
        ("NP outside fuselage nose-to-tail", (stations < 0) | (stations > fuselage)),
        ("NP outside projected airframe", out > 0),
        ("NP more than 1 MAC outside projected airframe", out > chord),
        (f"Smallest MAC decile (≤ {chord_decile:.4f} m)", chord <= chord_decile),
        ("Other MACs", chord > chord_decile),
        ("Global · smallest MAC decile", (phase[:, None] == "global") & (chord <= chord_decile)),
        ("Global · other MACs", (phase[:, None] == "global") & (chord > chord_decile)),
        ("Absolute requested static margin ≤ 2% MAC", abs(target_margin) <= NEUTRAL_BAR),
        ("Generator sanity gate passes", sane[:, None]),
    ]
    positive = lift > 0
    plausible = positive & (out <= 0)
    alternative = [
        ("All points (spec)", True),
        (f"Truth CLα > {WEAK_LIFT:g}/rad", lift > WEAK_LIFT),
        ("Positive truth CLα and NP inside projected airframe", plausible),
    ]
    if runtime is not None:
        trim_ok, balance_ok, cg = runtime
        actual_margin = (cg[:, None] + stations) / chord
        groups += [
            ("Absolute achieved truth static margin ≤ 2% MAC", abs(actual_margin) <= NEUTRAL_BAR),
            ("Truth battery can achieve target margin at 16 m/s", balance_ok[:, None]),
            ("Truth attached trim at same O3 speed and within O1 MTOW", trim_ok),
        ]
        alternative += [
            ("Positive truth CLα, O1 MTOW, same-speed attached truth trim", positive & trim_ok),
            ("Above plus truth battery balance at 16 m/s", positive & trim_ok & balance_ok[:, None]),
        ]
    _group_table(lines, error, tail, groups)
    lines += ["### Truth-only alternative cohorts", "",
              "Each row applies the same O5 error to a stated cohort. Coverage counts are design-speed points. "
              "Trim is the runtime's constrained equilibrium test inside the A.2 dense α segment. "
              "The trim cohorts permit negative static margin as in §3.1. These are diagnostic cohorts.", ""]
    _group_table(lines, error, tail, alternative)
    lines += ["### Conditioning and slope attribution", "",
              "With truth slopes L and M and fitted slopes L̂ and M̂, the signed error is "
              "(M̂ − M)/L̂ − (M/L)(L̂ − L)/L̂. The terms can cancel. "
              "For perturbations of truth, the sensitivity magnitudes are 1/|L| and |M|/L² "
              "per unit of pitch and lift slope respectively.", "",
              "| Quantity | All median | Tail median | All p95 | Tail p95 |",
              "|---|---:|---:|---:|---:|"]
    with np.errstate(divide="ignore", invalid="ignore"):
        quantities = [
            ("Absolute truth CLα (1/rad)", abs(lift)),
            ("Absolute predicted CLα (1/rad)", abs(pred_lift)),
            ("Absolute truth NP − reference (% MAC)", 100 * abs(truth)),
            ("MAC (m)", chord),
            ("Absolute requested static margin (% MAC)", 100 * abs(target_margin)),
            ("Absolute NP error (m)", error * chord),
            ("Truth pitch sensitivity magnitude", 1 / abs(lift)),
            ("Truth lift sensitivity magnitude", abs(pitch) / lift**2),
            ("Absolute CLα error (1/rad)", abs(pred_lift - lift)),
            ("Absolute Cmα error (1/rad)", abs(pred_pitch - pitch)),
            ("Absolute pitch term (% MAC)", 100 * abs((pred_pitch - pitch) / pred_lift)),
            ("Absolute lift term (% MAC)", 100 * abs(truth * (pred_lift - lift) / pred_lift)),
        ]
    if runtime is not None:
        quantities.append(("Absolute achieved truth static margin (% MAC)", 100 * abs(actual_margin)))
    for name, values in quantities:
        values = np.broadcast_to(values, error.shape)
        lines.append(f"| {name} | {percentile(values, .5):.4g} | {percentile(values[tail], .5):.4g} | "
                     f"{percentile(values):.4g} | {percentile(values[tail]):.4g} |")
    lines += ["", "Worst point per speed", "",
              "| Speed (m/s) | Design hash | Layout | Truth CLα | Predicted CLα | Truth NP (% MAC from ref) | Error (% MAC) |",
              "|---|---|---|---:|---:|---:|---:|"]
    for v, speed in enumerate(schema.V_MS):
        if np.isnan(error[:, v]).all():
            lines.append(f"| {speed:g} | undefined | | | | | |")
            continue
        i = np.nanargmax(error[:, v])
        lines.append(f"| {speed:g} | `{hashes[i]}` | {layouts[i]} | {lift[i, v]:.4g} | "
                     f"{pred_lift[i, v]:.4g} | {100 * truth[i, v]:.4g} | {100 * error[i, v]:.4g} |")
    lines.append("")
    if regenerate_workers:
        _regeneration_table(lines, raw, truth, prediction, source, tail, regenerate_workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="original O7 run directory")
    parser.add_argument("--checkpoint", required=True, type=Path, help="baseline model")
    parser.add_argument("--compare", action="append", type=Path, default=[], help="additional model, repeatable")
    parser.add_argument("--device", default="cpu")
    # Project choice: modest batch size to allow concurrent analysis and training.
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--split", choices=("val", *TESTS), action="append")
    parser.add_argument("--trim", action="store_true", help="evaluate attached truth trim on the random holdout")
    parser.add_argument("--regenerate-workers", default=0, type=int,
                        help="parallel fresh AeroBuildup random-holdout polars, 0 skips")
    parser.add_argument("--output", type=Path, help="write markdown here, otherwise write to stdout")
    opts = parser.parse_args(argv)
    if opts.batch_size < 1 or opts.regenerate_workers < 0:
        parser.error("batch size must be positive and regeneration workers must be nonnegative")

    paths = [opts.checkpoint, *opts.compare]
    device = torch.device(opts.device)
    dataset = load_data([opts.data])
    ensembles = [load_ensemble(path, device) for path in paths]
    for ensemble in ensembles:
        verify_holdouts(dataset, ensemble.held_out)
        if set(dataset.hashes[dataset.split["val"]]) != set(ensemble.held_out["val"]):
            raise ValueError("validation differs from the checkpoint's frozen validation hashes")
    baseline_commit = ensembles[0].provenance.get("commit", "unavailable")
    base = os.getenv("AERODECK_GIT_COMMIT", "unavailable")
    command = shlex.join((sys.executable, "-m", __spec__.name, *(sys.argv[1:] if argv is None else argv)))
    lines = ["# Neutral-point error analysis", "", f"Analysis base commit `{base}`. "
             f"Baseline checkpoint base commit `{baseline_commit}`.", "",
             f"Analysis module SHA-256 `{sha256(Path(__file__).read_bytes()).hexdigest()}`.", "",
             f"`{command}`", "",
             f"O5 pools the three A.2 speeds at α = β = δ = 0. The deck uses the secant across "
             f"{SECANT[0]:g}° and {SECANT[1]:g}°. The bar is {NEUTRAL_BAR:.0%} MAC at p95. "
             "Undefined truth is omitted. An undefined prediction with defined truth has infinite error.",
             f"The corpus contains {len(dataset.hashes):,} finite unique designs "
             f"after {dataset.skipped:,} skips.", "",
             "## Acceptance and comparison", "",
             "| Split | Checkpoint | Designs | Finite / defined | p50 (% MAC) | O5 p95 (% MAC) | Cmα sign | Mean table NRMSE |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    diagnostic = []
    for split in opts.split or ("val", *TESTS):
        indices = dataset.split[split]
        if not len(indices):
            continue
        print(f"Scoring {split}: {len(indices):,} designs", file=sys.stderr, flush=True)
        random = split == "test_random"
        truth, predictions, scores, runtime = collect(
            dataset, indices, ensembles, device, opts.batch_size, truth_trim=random and opts.trim)
        for path, score in zip(paths, scores):
            error = np.concatenate(score.neutral)
            p95, finite, defined = score.neutral_p95()
            hits, total = score.sign["Cm_alpha"]
            lines.append(f"| {split} | {path.name} | {len(indices):,} | {finite:,}/{defined:,} | "
                         f"{100 * percentile(error, .5):.3f} | {100 * p95:.3f} | "
                         f"{hits / total:.2%} | {score.table_score:.4f} |")
        if random:
            hashes = dataset.hashes[indices]
            source, phase, code, sane = shard_metadata(opts.data, hashes)
            raw = dataset.data["raw"][indices]
            refs = np.stack(reference_values(raw), -1)
            _diagnostic(diagnostic, raw, refs, hashes, dataset.layouts[indices], source, phase, code, sane,
                        truth, predictions[0], runtime, opts.regenerate_workers)
            if len(predictions) > 1:
                errors = [neutral_error(neutral_chords(truth), neutral_chords(slopes)) for slopes in predictions]
                diagnostic += ["### Random-holdout paired comparisons", "",
                               f"The 95% percentile intervals use {BOOTSTRAP_DRAWS} paired resamples "
                               "of whole designs and quantify finite-cohort variation for these checkpoints.", "",
                               "| Change | Difference in p95 (percentage points MAC) | 95% interval |",
                               "|---|---:|---:|"]
                for before, after in combinations(range(len(paths)), 2):
                    estimate, lo, hi = paired_p95_delta(errors[before], errors[after])
                    diagnostic.append(f"| {paths[before].stem} → {paths[after].stem} | {100 * estimate:+.3f} | "
                                      f"[{100 * lo:+.3f}, {100 * hi:+.3f}] |")
                diagnostic.append("")
                if runtime is not None:
                    credible = runtime[0] & (truth[:, 0] > 0)
                    diagnostic += ["### Comparison on the same truth-only trim cohort", "",
                                   "| Checkpoint | Points | p95 (% MAC) |", "|---|---:|---:|"]
                    for path, error in zip(paths, errors):
                        diagnostic.append(f"| {path.name} | {credible.sum():,} | "
                                          f"{100 * percentile(error[credible]):.3f} |")
                    diagnostic.append("")
    lines += ["", *diagnostic]
    if opts.output:
        write_report(opts.output, lines)
    else:
        print("\n".join(lines))


if __name__ == "__main__":
    main()
