"""Write one profile per design from an O7 index and/or fresh global samples."""

from argparse import ArgumentParser
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from aerodeck import schema
from aerodeck.analytic.catalogue import load as load_catalogue
from aerodeck.grammar import FIELD_INDEX, RAW_FIELDS, design_hash, layout_family, sample
from aerodeck.grammar.geometry import reference_values
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.builder import STEP_DIAGNOSTICS, derive
from aerodeck.runtime.deck import GRAVITY, RHO0
from aerodeck.runtime.envelope import StopReason
from aerodeck.runtime.labels import density_values
from aerodeck.surrogate.data import SPLITS, corner_mask, make_splits
from .reporting import report_header

MODULE = "aerodeck.validate.profiles"
# Project choices: keep GPU batches modest and scan enough index rows at once
# to fill a GPU batch on the sparse test_random split.
BATCH_SIZE = 256
INDEX_BATCH_SIZE = 16384
# Appendix A.2 middle airspeed knot for the scalar static margin.
MID_SPEED = len(schema.V_MS) // 2
# Project choice: a reproducible Sobol scramble separate from the O7 run seed.
FRESH_SEED = 20261205
# User-requested top 20; project choice of displayed percentiles for tails and median.
TOP_COUNT = 20
PERCENTILES = (5, 25, 50, 75, 95)
AERO_SHAPES = {
    "static": schema.STATIC_SHAPE, "rates": schema.RATES_SHAPE, "controls": schema.CONTROLS_SHAPE,
    "mask": schema.MASK_SHAPE, "refs": schema.REFS_SHAPE,
}
INDEX_FIELDS = {
    "hash": pa.string(), "layout": pa.string(), "phase": pa.string(),
    "index": pa.int64(), "shard": pa.string(), "flags": pa.uint16(),
    "sanity_pass": pa.bool_(), "low_reynolds": pa.bool_(),
    "generator_version": pa.string(), "code_hash": pa.string(),
}
DESCRIPTORS = {
    "static_margin_mac": f"Static margin at {schema.V_MS[MID_SPEED]:g} m/s (MAC fraction)",
    "max_ld": "Maximum L/D",
    "stall_speed_m_s": "Stall speed (m/s)",
    "max_level_speed_m_s": "Maximum level speed (m/s)",
    "v_omin_m_s": "Minimum operating airspeed (m/s)",
    "best_climb_rate_m_s": "Best climb rate (m/s)",
    "sustained_turn_rate_rad_s": "Sustained turn rate (rad/s)",
    "endurance_s": "Endurance (s)",
    "best_endurance_speed_m_s": "Best endurance speed (m/s)",
}
MODES = ("short_period", "dutch_roll", "roll", "spiral", "coupled_roll_spiral")
MODE_METRICS = {
    "short_frequency": "short_period_frequency_rad_s", "short_damping": "short_period_damping",
    "phugoid_frequency": "phugoid_frequency_rad_s", "phugoid_damping": "phugoid_damping",
    "dutch_frequency": "dutch_roll_frequency_rad_s", "dutch_damping": "dutch_roll_damping",
    "roll": "roll_eigenvalue_per_s", "roll_time": "roll_time_constant_s",
    "spiral": "spiral_eigenvalue_per_s", "spiral_double_time": "spiral_double_time_s",
    "coupled_roll_spiral_decay": "coupled_roll_spiral_decay_per_s",
}


@dataclass
class Batch:
    raw: np.ndarray
    indexed: dict
    aero: dict | None = None


def truth_tables(folder, indexed):
    """Gather selected rows from one O7 shard at a time, in index order."""
    shard_names = np.asarray(indexed["shard"])
    hashes = np.asarray(indexed["hash"])
    indices = np.asarray(indexed["index"])
    result = {}
    for name in np.unique(shard_names):
        if Path(name).name != name or not name.startswith("shard_") or not name.endswith(".npz"):
            raise ValueError(f"invalid O7 shard name {name!r}")
        selected = np.flatnonzero(shard_names == name)
        with np.load(folder / name, allow_pickle=False) as shard:
            offsets = indices[selected] - int(shard["start"].item())
            shard_hashes = shard["hash"].astype(str)
            if ((offsets < 0) | (offsets >= len(shard_hashes))).any() or not np.array_equal(
                shard_hashes[offsets], hashes[selected]
            ):
                raise ValueError(f"index and shard hashes disagree in {folder / name}")
            for key, shape in AERO_SHAPES.items():
                data = shard[key]
                if data.shape != (len(shard_hashes), *shape):
                    raise ValueError(f"invalid {key} shape in {folder / name}: {data.shape}")
                if key not in result:
                    dtype = bool if key == "mask" else np.float32
                    result[key] = np.empty((len(indices), *shape), dtype=dtype)
                result[key][selected] = data[offsets]
    return result


def indexed_batches(folder, *, split=None, frozen=None, need_truth=False, limit=None,
                    batch_size=BATCH_SIZE) -> Iterator[Batch]:
    """Read compact index columns even when the table shards are much larger than RAM."""
    columns = [*INDEX_FIELDS, *RAW_FIELDS]
    if split and frozen is None:
        columns.append("finite_failure")
    remaining = limit
    missing = set(frozen) if frozen is not None else None
    parquet = pq.ParquetFile(folder / "index.parquet")
    for chunk in parquet.iter_batches(batch_size=max(INDEX_BATCH_SIZE, batch_size), columns=columns):
        raw = np.column_stack([chunk[name].to_numpy(zero_copy_only=False) for name in RAW_FIELDS])
        hashes = np.asarray(chunk["hash"].to_pylist())
        if frozen is not None:
            selection = np.fromiter((key in frozen for key in hashes), dtype=bool, count=len(hashes))
            use = np.flatnonzero(selection)
        elif split:
            layouts = np.asarray(chunk["layout"].to_pylist())
            use = make_splits(hashes, layouts, corner_mask(raw))[split]
            use = use[~chunk["finite_failure"].to_numpy(zero_copy_only=False)[use]]
        else:
            use = np.arange(len(raw))
        use = use[:remaining]
        for start in range(0, len(use), batch_size):
            take = use[start:start + batch_size]
            selected = chunk.take(pa.array(take))
            indexed = {key: selected[key].to_pylist() for key in INDEX_FIELDS}
            raw_rows = raw[take]
            if design_hash(raw_rows) != indexed["hash"]:
                raise ValueError(f"design vectors and hashes disagree in {folder / 'index.parquet'}")
            if missing is not None:
                missing.difference_update(indexed["hash"])
            aero = truth_tables(folder, indexed) if need_truth else None
            yield Batch(raw_rows, indexed, aero)
        if remaining is not None:
            remaining -= len(use)
            if remaining == 0:
                return
    if missing:
        raise ValueError(f"{len(missing)} frozen {split} hashes are missing from {folder / 'index.parquet'}")


def fresh_batches(count, *, seed, batch_size, payload_mass, payload_x):
    for start in range(0, count, batch_size):
        raw = sample(min(batch_size, count - start), seed, "global", start=start,
                     payload_mass=payload_mass, payload_x=payload_x)
        yield Batch(raw, dict(hash=design_hash(raw), layout=layout_family(raw),
                              phase=["global"] * len(raw), fresh_sample_index=np.arange(start, start + len(raw))))


def arrow(values, *, known=None):
    """Export tensors with Arrow nulls for undefined values; retain signed infinities."""
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    values = np.asarray(values)
    if known is not None:
        if torch.is_tensor(known):
            known = known.detach().cpu().numpy()
        known = np.broadcast_to(known, values.shape)
    invalid = None if known is None else ~known.reshape(-1)
    if np.issubdtype(values.dtype, np.floating):
        nan = np.isnan(values.ravel())
        invalid = nan if invalid is None else invalid | nan
    result = pa.array(values.ravel(), mask=invalid)
    for size in reversed(values.shape[1:]):
        result = pa.FixedSizeListArray.from_arrays(result, size)
    return result


def struct(fields):
    return pa.StructArray.from_arrays(list(fields.values()), names=list(fields))


def source_profile(deck, *, step_test):
    d = deck.descriptors
    labels = deck.labels
    t = deck.trim
    limits = deck.power["limits"]
    trim = {
        "speed_m_s": arrow(t.speed), "alpha_rad": arrow(t.alpha), "beta_rad": arrow(t.beta),
        "bank_rad": arrow(t.state[..., 6]), "pitch_rad": arrow(t.state[..., 7]),
        "throttle": arrow(t.controls[..., -1]),
        "deflections_rad": struct({
            key: arrow(t.controls[..., i]) for i, key in enumerate(schema.CHANNELS)
        }),
        "force_residual": arrow(t.force_residual), "moment_residual": arrow(t.moment_residual),
        "out_of_grid": arrow(t.outside), "trim_ok": arrow(t.ok),
        "solver_failed": arrow(t.solver_failed),
        "controllable": arrow(labels["controllable"], known=t.ok),
        "actuator_ok": arrow(labels["actuator_ok"], known=t.ok),
        "unstable_double_time_s": arrow(labels["time_to_double"], known=t.ok),
        "tier2_level": arrow(labels["tier2"].to(torch.int8), known=t.ok),
        "tier2_modes": struct({
            key: arrow(labels["tier2_modes"][key].to(torch.int8), known=t.ok) for key in MODES
        }),
        "modes": struct({key: arrow(d["modes"][name], known=t.ok) for name, key in MODE_METRICS.items()}),
    }
    for field in ("lqr_ok", "closed_loop_ok", "step_test_ok", "step_test_outside", *STEP_DIAGNOSTICS):
        prefix = field.removesuffix("_ok") if field in ("lqr_ok", "closed_loop_ok") else "step_test"
        attempted = labels[f"{prefix}_attempted"] if step_test else torch.zeros_like(t.ok)
        absent = torch.full_like(t.speed, torch.nan) if field in STEP_DIAGNOSTICS else attempted
        trim[field] = arrow(labels.get(field, absent), known=attempted)

    # Deck.out_of_grid tracks the last interactive force lookup. The profile
    # combines trim grid exits with the continuation coverage flags.
    outside = t.outside.any(-1) | d["max_level_speed_censored"]
    outside |= deck.valid & d["stall_outside_grid"]
    validity = {key: arrow(deck.validity[key]) for key in
                ("numerical", "balance_ok", "structural_ok", "within_mtow", "battery_fits",
                 "powertrain_compatible")}
    validity.update(
        out_of_grid=arrow(outside),
        missing_part_data=arrow(~deck.validity["part_data_ok"] | ~labels["servo_rates_known"]),
        prop_curve_fully_covered=arrow(deck.validity["prop_data_covered"].flatten(1).all(-1)),
        cell_ac_impedance_proxy=arrow(limits["cell_ac_impedance_proxy"]),
        motor_peak_rating_only=arrow(limits["motor_peak_rating_only"]),
        prop_rpm_limit_known=arrow(torch.isfinite(limits["prop_rpm"])),
        servo_lag_known=arrow((torch.isfinite(deck.actuators["lag_s"]) | ~deck.mask).all(-1)),
    )
    tier1 = labels["tier1_evaluated"]
    uncertainty = {
        key: arrow(deck.uncertainty[raw_key]) if raw_key in deck.uncertainty else pa.nulls(len(deck), dtype)
        for key, raw_key, dtype in (
            ("ensemble_spread", "spread", pa.float32()),
            ("geometry_distance", "distance", pa.float32()),
            ("ood", "ood", pa.bool_()),
        )
    }
    scalars = {
        "static_margin_mac": d["static_margin"][:, MID_SPEED], "max_ld": d["max_LD"],
        "stall_speed_m_s": d["v_s"], "max_level_speed_m_s": d["v_omax"],
        "v_omin_m_s": d["v_omin"],
        "best_climb_rate_m_s": d["best_climb_rate"], "sustained_turn_rate_rad_s": d["sustained_turn_rate"],
        "endurance_s": d["endurance_seconds"], "best_endurance_speed_m_s": d["best_endurance_speed"],
        "max_level_speed_lower_bound_m_s": d["max_level_speed_lower_bound"],
        "turn_reference_speed_m_s": d["turn_reference_speed"],
    }
    return struct({
        "mass_kg": arrow(deck.mass),
        "wing_loading_n_m2": arrow(deck.mass * GRAVITY / deck.refs[:, 0]),
        **{key: arrow(value, known=deck.valid) for key, value in scalars.items()},
        "static_margin_grid_mac": arrow(d["static_margin"], known=deck.valid[:, None]),
        "stall_outside_grid": arrow(d["stall_outside_grid"], known=deck.valid),
        "max_level_speed_censored": arrow(d["max_level_speed_censored"], known=deck.valid),
        "up_stop": pa.array([StopReason(int(code)).name.lower() for code in d["up_stop"].cpu()]),
        "down_stop": pa.array([StopReason(int(code)).name.lower() for code in d["down_stop"].cpu()]),
        "control_limited": arrow(d["control_limited"], known=deck.valid),
        "trim_solver_failed": arrow(t.solver_failed.any(-1), known=deck.valid),
        "closed_loop_all_ok": arrow(labels["closed_loop_ok"].all(-1), known=labels["closed_loop_attempted"].all(-1))
        if step_test else pa.nulls(len(deck), pa.bool_()),
        "tier1": arrow(labels["tier1"], known=tier1),
        "tier1_evaluated": arrow(tier1),
        "tier1_envelope_censored": arrow(d["tier1_envelope_censored"], known=deck.valid),
        "tier1_linear": arrow(labels["tier1_linear"], known=deck.valid),
        "envelope_covered": arrow(d["envelope_covered"], known=deck.valid),
        "trim_all_ok": arrow(t.ok.all(-1), known=deck.valid),
        "controllable_all": arrow(labels["controllable"].all(-1), known=t.ok.all(-1)),
        "actuator_all_ok": arrow(labels["actuator_ok"].all(-1), known=t.ok.all(-1)),
        "servo_rates_known": arrow(labels["servo_rates_known"]),
        "lqr_all_ok": arrow(labels["lqr_ok"].all(-1), known=labels["lqr_attempted"].all(-1))
        if step_test else pa.nulls(len(deck), pa.bool_()),
        "step_test_all_ok": arrow(labels["step_test_ok"].all(-1), known=labels["step_test_attempted"].all(-1))
        if step_test else pa.nulls(len(deck), pa.bool_()),
        "validity": struct(validity),
        "uncertainty": struct(uncertainty),
        "trim": struct(trim),
    })


@torch.no_grad()
def profile_batch(batch, builder, sources, *, step_test=True, rho=RHO0):
    raw, index = batch.raw, batch.indexed
    cat = builder.catalogue
    area, span, _, _ = reference_values(raw)
    cols = {key: pa.array(index.get(key, [None] * len(raw)), type=dtype) for key, dtype in INDEX_FIELDS.items()}
    cols.update(
        input_origin=pa.array(["o7_index" if "index" in index else "fresh_global"] * len(raw)),
        fresh_sample_index=pa.array(index.get("fresh_sample_index", [None] * len(raw)), type=pa.int64()),
        span_m=arrow(span), wing_area_m2=arrow(area), aspect_ratio=arrow(span ** 2 / area),
    )
    for field, group in (("motor", "motors"), ("prop", "props"), ("cell", "cells")):
        ids = np.asarray([part["id"] for part in getattr(cat, group)])
        cols[field] = pa.array(ids[raw[:, FIELD_INDEX[field]].astype(int)])
    for field in ("battery_series", "battery_parallel"):
        cols[field] = arrow(raw[:, FIELD_INDEX[field]].astype(np.int16))
    cols["cells_total"] = arrow(raw[:, FIELD_INDEX["battery_series"]].astype(np.int16)
                                * raw[:, FIELD_INDEX["battery_parallel"]].astype(np.int16))

    for source in sources:
        if source == "surrogate":
            deck = builder.build(raw, derive_quantities=False, rho=rho)
        else:
            deck = builder.build_from_tables(raw, batch.aero, derive_quantities=False, rho=rho)
        derive(deck, with_step_test=step_test, envelope_config=builder.envelope_config)
        cols[source] = source_profile(deck, step_test=step_test)
        del deck
    return pa.table(cols)


CRITERIA = {
    "tier1_linear": "Linear Tier 1 candidate",
    "envelope_covered": "Full envelope covered",
    "trim_all_ok": "Trim at all speeds",
    "controllable_all": "Controllable at all trim speeds",
    "actuator_all_ok": "Actuator response at all trim speeds",
    "servo_rates_known": "Servo transit rates known",
    "lqr_all_ok": "LQR solved at all trim speeds",
    "step_test_all_ok": "Legacy step diagnostic passed at all trim speeds",
}
TIER2 = {"trim.tier2_level": "Overall", **{
    f"trim.tier2_modes.{mode}": mode.replace("_", " ").capitalize() for mode in MODES
}}
SCREEN_FLAGS = {
    "validity.numerical": "Numerically valid",
    "validity.within_mtow": "Within MTOW class",
    "validity.balance_ok": "Battery placement meets target balance",
    "validity.battery_fits": "Battery fits",
    "validity.powertrain_compatible": "Powertrain compatible",
    "validity.out_of_grid": "Out of grid",
    "validity.missing_part_data": "Missing required part data",
    "validity.prop_curve_fully_covered": "APC map fully covered",
    "validity.prop_rpm_limit_known": "Propeller RPM limit known",
    "validity.servo_lag_known": "Servo lag known",
    "validity.cell_ac_impedance_proxy": "Uses cell AC-impedance proxy",
    "stall_outside_grid": "Stall outside grid",
    "max_level_speed_censored": "Maximum level speed right-censored",
    "tier1_envelope_censored": "Tier 1 envelope censored by speed grid",
    "uncertainty.ood": "Ensemble OOD",
}
AGREEMENT_LABELS = {
    "tier1": "Tier 1 flyable",
    "tier1_evaluated": "Tier 1 evaluated",
    **CRITERIA,
    "max_level_speed_censored": SCREEN_FLAGS["max_level_speed_censored"],
    "tier1_envelope_censored": SCREEN_FLAGS["tier1_envelope_censored"],
    **{key: f"Tier 2 {name.lower()}" for key, name in TIER2.items()},
}


def summary_arrays(path, source):
    names = ("tier1", "tier1_evaluated", *DESCRIPTORS, *CRITERIA, *SCREEN_FLAGS, *TIER2, "trim.speed_m_s")
    selected = pq.read_table(path, columns=[f"{source}.{key}" for key in names])
    result = {}
    for key, column in zip(names, selected.columns):
        col = column.combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            values = col.values.cast(pa.float64()).to_numpy(zero_copy_only=False)
            result[key] = values.reshape(len(col), col.type.list_size)
        else:
            result[key] = col.cast(pa.float64()).to_numpy(zero_copy_only=False)
    return result


def md_table(lines, header, rows):
    lines.extend(["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"])
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    lines.append("")


def number(value):
    return f"{value:.5g}" if np.isfinite(value) else "—"


def rate(count, total):
    return f"{count / total:.1%}" if total else "—"


def source_summary(lines, source, hashes, layouts, origins, values):
    outcome = values["tier1"]
    lines.extend([f"## {source.capitalize()} profiles", "", "### Tier 1 by layout", ""])
    rows = []
    groups = [("All", np.ones(len(layouts), dtype=bool))]
    if len(np.unique(origins)) > 1:
        groups.extend((f"All ({origin})", origins == origin) for origin in np.unique(origins))
    groups.extend((name, layouts == name) for name in np.unique(layouts))
    for name, mask in groups:
        sample_outcome = outcome[mask]
        passed = (sample_outcome == 1).sum()
        failed = (sample_outcome == 0).sum()
        total = len(sample_outcome)
        rows.append((name, f"{total:,}", f"{passed:,}", f"{failed:,}", f"{total - passed - failed:,}",
                     rate(passed, total), rate(passed, passed + failed)))
    md_table(lines, ("Layout", "Designs", "Pass", "Fail", "Unevaluated", "Pass / all", "Pass / evaluated"), rows)

    lines.extend(["### Tier 1 criteria and validity flags", ""])
    rows = []
    for key, label in (CRITERIA | SCREEN_FLAGS).items():
        known = np.isfinite(values[key]).sum()
        passed = (values[key] == 1).sum()
        rows.append((label, f"{passed:,}", f"{known - passed:,}", f"{len(outcome) - known:,}", rate(passed, known)))
    md_table(lines, ("Criterion or flag", "True", "False", "Unknown", "True / known"), rows)

    lines.extend(["### Tier 2 levels at converged trim points", ""])
    # Runtime handling_levels uses 0 for cases outside MIL-F-8785C levels 1–3.
    rows = [(name, *((values[key] == level).sum() for level in range(4)), np.isnan(values[key]).sum())
            for key, name in TIER2.items()]
    md_table(lines, ("Mode", "Outside levels or unidentified", "Level 1", "Level 2", "Level 3", "Untrimmed"), rows)

    lines.extend(["### Descriptor percentiles", ""])
    rows = []
    for key, label in DESCRIPTORS.items():
        finite = values[key][np.isfinite(values[key])]
        percentiles = np.percentile(finite, PERCENTILES) if len(finite) else [np.nan] * len(PERCENTILES)
        rows.append((label, f"{len(finite):,}", f"{len(outcome) - len(finite):,}", *map(number, percentiles)))
    md_table(lines, ("Descriptor", "Finite", "Unavailable", *(f"P{q}" for q in PERCENTILES)), rows)

    for key in ("endurance_s", "max_ld"):
        scores = values[key]
        candidates = np.flatnonzero((outcome == 1) & np.isfinite(scores))
        best = candidates[np.lexsort((hashes[candidates], -scores[candidates]))[:TOP_COUNT]]
        lines.extend([f"### Top {TOP_COUNT} Tier 1 passes by {DESCRIPTORS[key]}", ""])
        if not len(best):
            lines.extend(["No Tier 1 passes with a finite value.", ""])
            continue
        md_table(lines, ("Design hash", "Layout", "Endurance (s)", "Maximum L/D"),
                 ((hashes[i], layouts[i], number(values["endurance_s"][i]), number(values["max_ld"][i]))
                  for i in best))


def agreement_summary(lines, truth, surrogate):
    lines.extend([
        "## Truth versus surrogate agreement", "",
        "Pairing uses the design hash. Tier 1 agreement uses designs evaluated by both sources. "
        "The sources can have different covered speed intervals. "
        "Tier 2 compares corresponding low, middle and high trim slots with a converged solution in both "
        "decks. Their absolute airspeeds can differ when the envelopes differ.", "",
    ])
    rows = []
    for key, label in AGREEMENT_LABELS.items():
        a, b = truth[key], surrogate[key]
        pair = np.isfinite(a) & np.isfinite(b)
        count = pair.sum()
        matches = (a[pair] == b[pair]).sum()
        rows.append((label, f"{count:,}", f"{matches:,}", rate(matches, count),
                     f"{(np.isfinite(a) & ~np.isfinite(b)).sum():,}",
                     f"{(np.isfinite(b) & ~np.isfinite(a)).sum():,}"))
    md_table(lines, ("Label", "Pairs", "Matches", "Agreement", "Truth only known", "Surrogate only known"), rows)
    trim_pair = np.isfinite(truth["trim.tier2_level"]) & np.isfinite(surrogate["trim.tier2_level"])
    if trim_pair.any():
        speed_error = abs(surrogate["trim.speed_m_s"][trim_pair] - truth["trim.speed_m_s"][trim_pair])
        median, p95 = np.percentile(speed_error, (50, 95))
        lines.extend([f"Paired trim slots differ in speed by a median of {number(median)} m/s "
                      f"and a P95 of {number(p95)} m/s.", ""])
    outcomes = ("Pass", "Fail", "Unevaluated")
    a, b = (np.nan_to_num(values["tier1"], nan=-1) for values in (truth, surrogate))
    lines.extend(["### Tier 1 outcome counts", ""])
    md_table(lines, ("Truth / surrogate", *outcomes), (
        (name, *((np.count_nonzero((a == i) & (b == j))) for j in (1, 0, -1)))
        for name, i in zip(outcomes, (1, 0, -1))
    ))
    lines.extend(["Errors are surrogate minus truth. Maximum level speed errors use two finite, "
                  "uncensored estimates. The censoring agreement is reported above.", ""])
    rows = []
    for key, label in DESCRIPTORS.items():
        a, b = truth[key], surrogate[key]
        pair = np.isfinite(a) & np.isfinite(b)
        error = b[pair] - a[pair]
        metrics = (error.mean(), np.square(error).mean() ** .5, *np.percentile(abs(error), (50, 95))) if len(error) else (
            np.nan, np.nan, np.nan, np.nan
        )
        rows.append((label, f"{len(error):,}", f"{np.isfinite(a).sum():,}", f"{np.isfinite(b).sum():,}",
                     *map(number, metrics)))
    md_table(lines, ("Descriptor", "Pairs", "Truth finite", "Surrogate finite", "Bias", "RMSE",
                     "Median abs. error", "P95 abs. error"), rows)

    a, b = truth["max_ld"], surrogate["max_ld"]
    pair = np.isfinite(a) & np.isfinite(b)
    if pair.any():
        error = b[pair] - a[pair]
        positive_truth = a[pair] > 0
        lines.extend([
            "### Paired maximum L/D error distribution", "",
            f"The surrogate underpredicted {np.count_nonzero(error < 0):,} of {len(error):,} paired "
            "designs. Relative errors use pairs with positive truth L/D.", "",
        ])
        rows = []
        for label, values in (
            ("Signed error", error),
            ("Absolute error", np.abs(error)),
            ("Signed relative error (%)", 100 * error[positive_truth] / a[pair][positive_truth]),
        ):
            percentiles = np.percentile(values, PERCENTILES) if len(values) else [np.nan] * len(PERCENTILES)
            rows.append((label, f"{len(values):,}", *map(number, percentiles)))
        md_table(lines, ("Maximum L/D error", "Pairs", *(f"P{q}" for q in PERCENTILES)), rows)


def write_summary(parquet, markdown, sources, *, seconds, step_test, cuda_mib=None, rho=RHO0):
    common = pq.read_table(parquet, columns=["hash", "layout", "input_origin"])
    hashes, layouts, origins = (np.asarray(common[key].to_pylist()) for key in common.column_names)
    lines = report_header("Aircraft profiles", MODULE)
    if cuda_mib is not None:
        lines.extend([f"Peak PyTorch CUDA allocation {cuda_mib:.0f} MiB.", ""])
    lines.extend([
        f"{len(common):,} unique designs. Profile generation and Parquet writing took {seconds:.2f} s.",
        "",
        f"Tier 1 evaluates level-flight continuation at {rho:g} kg/m³. The probes are the minimum "
        "operating speed, the geometric midpoint and an interior point below the thrust endpoint. "
        "A grid-censored endpoint or a failed prerequisite fails Tier 1.",
        "The 30-second closed-loop validity check was enabled. Step responses are diagnostics." if step_test else
        "Closed-loop flight was disabled. Designs still eligible after the linear checks "
        "have an unevaluated Tier 1 outcome.",
        "",
        "Maximum L/D, climb, turn and endurance are neutral-control polar diagnostics. "
        "A censored maximum level speed has a lower bound and an empty point estimate. "
        "Missing required part data checks mass inputs and servo transit rates. "
        "Servo lag, APC coverage, and cell AC-impedance substitution have separate fields.",
        "",
    ])
    if (origins == "fresh_global").any():
        lines.extend(["Fresh designs can be reproduced from `fresh_sample_index` and the seed and payload "
                      "stored in the Parquet metadata.", ""])
    results = {}
    for source in sources:
        directions = ("up_stop", "down_stop")
        stops = pq.read_table(parquet, columns=[f"{source}.{name}" for name in directions])
        lines.extend([f"### {source.title()} continuation stops", ""])
        md_table(lines, ("Direction", "Stop reason", "Designs"), [
            (direction, reason, int(count))
            for direction, column in zip(directions, stops.columns, strict=True)
            for reason, count in zip(*np.unique(column.to_pylist(), return_counts=True), strict=True)
        ])
        results[source] = summary_arrays(parquet, source)
        source_summary(lines, source, hashes, layouts, origins, results[source])
    if len(sources) == 2:
        agreement_summary(lines, results["truth"], results["surrogate"])
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(opts):
    sources = ("surrogate", "truth") if opts.source == "both" else (opts.source,)
    need_truth = "truth" in sources
    catalogue = load_catalogue()
    builder = DeckBuilder(opts.checkpoint, catalogue, device=opts.device)
    frozen = None
    if opts.split and builder.ensemble is not None:
        splits = builder.ensemble.held_out
        if splits is None or opts.split not in splits:
            raise ValueError(f"checkpoint lacks frozen {opts.split} membership")
        frozen = set(splits[opts.split])

    seen = set()
    batches = []
    if opts.data is not None:
        batches.append(indexed_batches(opts.data, split=opts.split, frozen=frozen, need_truth=need_truth,
                                       limit=opts.limit, batch_size=opts.batch_size))
    if opts.fresh:
        batches.append(fresh_batches(opts.fresh, seed=opts.fresh_seed, batch_size=opts.batch_size,
                                     payload_mass=opts.payload_mass, payload_x=opts.payload_x))

    out_parquet = Path(f"{opts.out}.parquet")
    out_markdown = Path(f"{opts.out}.md")
    if opts.data and out_parquet.resolve() == (opts.data / "index.parquet").resolve():
        raise ValueError("--out would overwrite the O7 index")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".profiles-", dir=out_parquet.parent) as directory:
        parquet = Path(directory) / out_parquet.name
        markdown = Path(directory) / out_markdown.name
        writer = None
        runtime_seconds = 0.0
        start = perf_counter()
        try:
            for stream in batches:
                for batch in stream:
                    hashes = batch.indexed["hash"]
                    unique = set(hashes)
                    if len(unique) != len(hashes) or seen & unique:
                        raise ValueError("duplicate design hash in profile inputs; use a different fresh seed or index")
                    seen.update(unique)
                    tick = perf_counter()
                    table = profile_batch(batch, builder, sources, step_test=not opts.linear_only, rho=opts.rho)
                    runtime_seconds += perf_counter() - tick
                    if writer is None:
                        metadata = {
                            "aerodeck_schema_version": schema.SCHEMA_VERSION,
                            "profile_sources": ",".join(sources),
                            "rho_kg_m3": str(opts.rho),
                            "checkpoint": str(opts.checkpoint or ""),
                            "o7_index": str(opts.data / "index.parquet") if opts.data is not None else "",
                            "split": opts.split or "all",
                            "fresh_seed": str(opts.fresh_seed) if opts.fresh else "",
                            "fresh_payload_mass_kg": str(opts.payload_mass) if opts.fresh else "",
                            "fresh_payload_x_m": str(opts.payload_x) if opts.fresh else "",
                        }
                        writer = pq.ParquetWriter(parquet, table.schema.with_metadata(metadata))
                    writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        if not seen:
            raise ValueError("no designs matched the requested inputs")
        elapsed = perf_counter() - start
        cuda_mib = (torch.cuda.max_memory_allocated(builder.device) / 1024 ** 2
                    if builder.device.type == "cuda" else None)
        write_summary(parquet, markdown, sources, seconds=elapsed, step_test=not opts.linear_only, cuda_mib=cuda_mib, rho=opts.rho)
        parquet.replace(out_parquet)
        markdown.replace(out_markdown)
    print(f"{len(seen):,} profiles in {elapsed:.2f} s ({runtime_seconds:.2f} s build/export); "
          f"{out_parquet} and {out_markdown}", flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("surrogate", "truth", "both"), default="surrogate")
    parser.add_argument("--data", type=Path, help="O7 run containing index.parquet and, for truth, table shards")
    parser.add_argument("--checkpoint", type=Path, help="surrogate checkpoint; freezes split membership when supplied")
    parser.add_argument("--split", choices=tuple(name for name in SPLITS if name != "train"),
                        help="select an O7 holdout or validation split; default profiles the full index")
    parser.add_argument("--fresh", type=int, default=0, metavar="N", help="append N fresh surrogate-only global samples")
    parser.add_argument("--fresh-seed", type=int, default=FRESH_SEED)
    # Section 3.1 mission inputs. Match the empty-bay default of dataset.plan.Run.
    parser.add_argument("--payload-mass", type=float, default=0.0, help="fresh-sample payload mass in kg")
    parser.add_argument("--payload-x", type=float, default=0.0, help="fresh-sample payload station aft of nose in m")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="limit indexed rows for a smoke run")
    parser.add_argument("--rho", type=float, default=RHO0, help="Map datum density in kg/m³")
    parser.add_argument("--linear-only", action="store_true", help="skip nonlinear Tier 1 and step diagnostics")
    parser.add_argument("--out", type=Path, required=True, help="output stem for .parquet and .md")
    opts = parser.parse_args(argv)
    try:
        density_values([opts.rho])
    except ValueError as error:
        parser.error(str(error))
    if opts.source != "truth" and opts.checkpoint is None:
        parser.error("--checkpoint is required for surrogate profiles")
    if opts.source != "surrogate" and (opts.data is None or opts.fresh):
        parser.error("truth profiles require --data and cannot include fresh samples")
    if opts.data is None and (not opts.fresh or opts.split or opts.limit):
        parser.error("supply --data or --fresh; --split and --limit require --data")
    if opts.fresh < 0 or opts.fresh_seed < 0 or opts.batch_size < 1 or (opts.limit is not None and opts.limit < 1):
        parser.error("fresh count and seed must be nonnegative; batch size and limit must be positive")
    run(opts)


if __name__ == "__main__":
    main()
