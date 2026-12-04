"""Summarize matched design rankings and probe endurance with constrained trim."""

from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import pyarrow.parquet as pq

from aerodeck import schema
from aerodeck.dataset.plan import atomic_write
from aerodeck.dataset.report import ATTACHED_ALPHA, GATE, NON_SMOOTHNESS_GATE
from aerodeck.truth.sanity import BIT_FIELDS, GATE_MASK, smoothness_on_alpha_subset
from .profiles import indexed_batches, md_table
from .verify_top import DISPLAY_COUNT, MODULE, RANK_METRICS, finite, select_rankings, union

DESCRIPTORS = {
    "endurance_s": ("Endurance (s)", 1),
    "max_ld": ("Maximum L/D", 1),
    "stall_speed_m_s": ("Stall speed (m/s)", 1),
    # Appendix A.2 central knot. Convert a MAC fraction to percentage points.
    "static_margin_mac": (f"Static margin at {schema.V_MS[len(schema.V_MS) // 2]:g} m/s (% MAC)", 100),
}
# User's 14-hour question and the definition of an hour in SI seconds.
SECONDS_PER_HOUR = 3600
LONG_ENDURANCE_S = 14 * SECONDS_PER_HOUR
# Project choice: five extremes per metric show outliers without reproducing the entire cohort.
OUTLIER_COUNT = 5
PACK_FLAGS = ("battery_fits", "balance_ok", "within_mtow", "structural_ok", "powertrain_compatible")


def value(number, spec=".4g"):
    return format(number, spec) if finite(number) else "—"


def label(flag):
    return {True: "Pass", False: "Fail", None: "Unevaluated"}[flag]


def yes_no(flag):
    return {True: "yes", False: "no", None: "—"}[flag]


def ranked_truth(rows, metric, *, tier1=False):
    eligible = (row for row in rows if finite(row["truth"][metric])
                and (not tier1 or row["truth"]["tier1"] is True))
    return sorted(eligible, key=lambda row: (-row["truth"][metric], row["hash"]))


def pack_screen(profile):
    """Report the intersection of existing build and powertrain flags."""
    return all(profile["validity"][key] is True for key in PACK_FLAGS)


def load_pairs(path, paired, selected, checkpoint, data):
    original = pq.read_table(path, columns=["hash", "surrogate"], filters=[("hash", "in", list(selected))])
    checked = pq.read_table(paired)
    original_meta, paired_meta = (table.schema.metadata or {} for table in (original, checked))
    checkpoint_names = (meta.get(b"checkpoint", b"").decode() for meta in (original_meta, paired_meta))
    if any(not name or Path(name).resolve() != checkpoint.resolve() for name in checkpoint_names):
        raise ValueError("supplied checkpoint path differs from a profile's recorded checkpoint")
    indexed = paired_meta.get(b"o7_index", b"").decode()
    if not indexed or Path(indexed).resolve() != (data / "index.parquet").resolve():
        raise ValueError("paired profiles were produced from a different O7 index")
    rows = checked.to_pylist()
    originals = {row["hash"]: row["surrogate"] for row in original.to_pylist()}
    if len(rows) != len(selected) or {row["hash"] for row in rows} != set(selected):
        raise ValueError("paired profiles do not match the exact union of the selected hashes")
    if len(originals) != len(selected):
        raise ValueError("an original selected profile is missing")
    by_hash = {}
    for row in rows:
        h = row["hash"]
        if row["layout"] != selected[h]["layout"] or row["truth"] is None or row["surrogate"] is None:
            raise ValueError(f"missing matched truth/surrogate data for {h}")
        by_hash[h] = row | {"original": originals[h]}
    return by_hash


def errors(rows, metric, *, left="original", right="truth"):
    scale = DESCRIPTORS[metric][1]
    return [(row, (row[left][metric] - row[right][metric]) * scale) for row in rows
            if finite(row[left][metric]) and finite(row[right][metric])]


def reasons(profile):
    """List observed failed checks for a truth result."""
    if profile["tier1"] is None:
        return "unevaluated"
    if profile["tier1"]:
        return "—"
    tests = {"trim_all_ok": "trim", "controllable_all": "controllability", "actuator_all_ok": "actuators",
             "servo_rates_known": "servo data", "lqr_all_ok": "LQR", "step_test_all_ok": "step"}
    failed = [name for key, name in tests.items() if profile[key] is False]
    return ", ".join(failed) or "envelope/prerequisite"


def rank_map(rows):
    return {row["hash"]: i for i, row in enumerate(rows, 1)}


def summarize_ranking(lines, metric, cohort, all_rows):
    rows = [all_rows[item["hash"]] for item in cohort]
    original_rank = rank_map(rows)
    all_truth = ranked_truth(all_rows.values(), metric)
    truth_order = ranked_truth(all_rows.values(), metric, tier1=True)
    cohort_order = ranked_truth(rows, metric, tier1=True)
    raw_rank, truth_rank, within_rank = map(rank_map, (all_truth, truth_order, cohort_order))
    n = len(rows)
    outcomes = Counter(row["truth"]["tier1"] for row in rows)
    ood = Counter(row["original"]["uncertainty"]["ood"] for row in rows)
    survivor_flags = Counter(row["original"]["uncertainty"]["ood"]
                             for row in rows if row["truth"]["tier1"] is True)
    truth_top = truth_order[:DISPLAY_COUNT]
    original_top = rows[:DISPLAY_COUNT]
    overlap = len(set(rank_map(original_top)) & set(rank_map(truth_top)))
    retained = sum(row["truth"]["tier1"] is True for row in original_top)
    failures = Counter(name for row in rows if row["truth"]["tier1"] is False
                       for name in reasons(row["truth"]).split(", "))
    failed_checks = ", ".join(f"{name} {total}" for name, total in failures.most_common())
    floor = schema.V_MS[0]
    on_floor = [sum(row[source]["best_endurance_speed_m_s"] == floor for row in rows)
                for source in ("original", "truth")]
    stall_outside = [sum(row[source]["stall_outside_grid"] is True for row in rows)
                     for source in ("original", "truth")]
    lines.extend([
        f"## Selection by {RANK_METRICS[metric]}", "",
        f"Truth Tier 1 **{outcomes[True]}/{n} pass**, {outcomes[False]} fail, {outcomes[None]} unevaluated. "
        f"{sum(row['truth']['tier1'] is True and pack_screen(row['truth']) for row in rows)} also pass the pack, "
        "target balance, MTOW, structure and powertrain checks. "
        f"The optimum endurance speed equals the {floor:g} m/s table floor for {on_floor[0]}/{n} original "
        f"and {on_floor[1]}/{n} truth profiles.", "",
        f"The stall crossing falls outside the speed grid for {stall_outside[0]}/{n} original and "
        f"{stall_outside[1]}/{n} truth profiles.", "",
        f"Original surrogate OOD is flagged on {ood[True]}/{n} designs ({ood[None]} unknown), including "
        f"{survivor_flags[True]}/{outcomes[True]} truth passes. "
        f"{sum(row['truth']['tier1_envelope_censored'] is True for row in cohort_order)} truth passes with a "
        "finite ranking score have a censored or guarded test envelope.", "",
        (f"Counts of failed checks can overlap. {failed_checks}." if failures else "No evaluated failures."), "",
        "### Paired descriptor error", "",
    ])
    stats = []
    outliers = []
    for key, (description, scale) in DESCRIPTORS.items():
        pairs = errors(rows, key)
        delta = np.asarray([error for _, error in pairs])
        metrics = (delta.mean(), np.sqrt(np.mean(delta ** 2)), *np.percentile(abs(delta), (50, 95))) if len(pairs) else (
            None, None, None, None
        )
        stats.append((description, len(pairs), *map(value, metrics)))
        for row, error in sorted(pairs, key=lambda item: (-abs(item[1]), item[0]["hash"]))[:OUTLIER_COUNT]:
            original, truth = row["original"], row["truth"]
            uncertainty = original["uncertainty"]
            outliers.append((description, row["hash"], original_rank[row["hash"]], label(truth["tier1"]),
                             value(original[key] * scale), value(truth[key] * scale), value(error, "+.4g"),
                             yes_no(uncertainty["ood"]), value(uncertainty["ensemble_spread"]),
                             value(uncertainty["geometry_distance"]), yes_no(row["low_reynolds"])))
    md_table(lines, ("Descriptor", "Finite pairs", "Bias", "RMSE", "Median absolute error",
                     "P95 absolute error"), stats)
    lines.extend([f"### Original top {DISPLAY_COUNT} on truth tables", "",
                  f"{retained}/{len(original_top)} of the original top designs retain Tier 1. "
                  f"{overlap}/{len(original_top)} appear in the truth Tier 1 top "
                  f"{len(truth_top)} of the verified union.", ""])
    spec = ",.0f" if metric == "endurance_s" else ".3f"
    md_table(lines, ("Original rank", "Hash", "Layout", "Surrogate", "Truth", "Truth Tier 1",
                     "Truth rank (all)", "Truth Tier 1 rank (cohort)", "Truth Tier 1 rank (union)", "Failed checks"),
             ((i, row["hash"], row["layout"], value(row["original"][metric], spec),
               value(row["truth"][metric], spec), label(row["truth"]["tier1"]), raw_rank.get(row["hash"], "—"),
               within_rank.get(row["hash"], "—"), truth_rank.get(row["hash"], "—"), reasons(row["truth"]))
              for i, row in enumerate(original_top, 1)))
    lines.extend([f"### Truth Tier 1 top {DISPLAY_COUNT} of the verified union", ""])
    md_table(lines, ("Truth rank", "Hash", "Layout", "Truth", "Original surrogate", "Original cohort rank",
                     "Pack and balance screen", "OOD"),
             ((i, row["hash"], row["layout"], value(row["truth"][metric], spec),
               value(row["original"][metric], spec), original_rank.get(row["hash"], "—"),
               yes_no(pack_screen(row["truth"])), yes_no(row["original"]["uncertainty"]["ood"]))
              for i, row in enumerate(truth_top, 1)))
    lines.extend(["### Largest paired errors and uncertainty", ""])
    md_table(lines, ("Descriptor", "Hash", "Original rank", "Truth Tier 1", "Surrogate", "Truth", "Error",
                     "OOD", "Spread", "Distance", "Low Re"), outliers)


def truth_diagnostics(data, all_rows, focus, device):
    """Use the M1 attached grid and solve truth trim on the existing speed sweep."""
    import torch

    from aerodeck.runtime import DeckBuilder
    from aerodeck.runtime.envelope import SWEEP_POINTS, envelope
    from aerodeck.runtime.trim import trim

    builder = DeckBuilder(None, device=device)
    checks, trim_results = {}, {}
    for batch in indexed_batches(data, frozen=set(all_rows), need_truth=True):
        hashes = batch.indexed["hash"]
        for i, h in enumerate(hashes):
            flags = batch.indexed["flags"][i]
            tables = (batch.aero[key][i] for key in ("static", "rates", "controls"))
            attached = smoothness_on_alpha_subset(*tables, ATTACHED_ALPHA)
            checks[h] = attached and (flags & NON_SMOOTHNESS_GATE) == 0
        take = [i for i, h in enumerate(hashes) if h in focus]
        if not take:
            continue
        with torch.no_grad():
            aero = {key: values[take] for key, values in batch.aero.items()}
            deck = builder.build_from_tables(batch.raw[take], aero, derive_quantities=False)
            profiles = [all_rows[hashes[i]]["truth"] for i in take]
            best = deck.mass.new_tensor([profile["best_endurance_speed_m_s"] for profile in profiles])
            bounds = deck.mass.new_tensor([(profile["trim"]["speed_m_s"][0], profile["trim"]["speed_m_s"][-1])
                                          for profile in profiles])
            sweep = torch.linspace(schema.V_MS[0], schema.V_MS[-1], SWEEP_POINTS,
                                   device=device, dtype=deck.mass.dtype).expand(len(deck), -1)
            speeds = torch.cat((best[:, None], bounds, sweep), dim=-1)
            solved = trim(deck, speeds)
            power, outside = deck.power_at(speeds, solved.controls[..., -1])
            watts = power[..., -1]
            valid = solved.ok & ~outside & (watts > 0)
            _, descriptors = envelope(deck, tier1_covered_envelope=True)
            in_envelope = descriptors["tier1_envelope_available"][:, None]
            inside = in_envelope & (speeds >= bounds[:, :1]) & (speeds <= bounds[:, 1:])
            available = torch.where(valid & inside, watts, torch.inf)
            power_min, point = available.min(-1)
            speed_min = speeds.gather(-1, point[:, None]).flatten()
            for i, j in enumerate(take):
                trim_results[hashes[j]] = (
                    deck.power["energy_wh"][i].item(), watts[i, 0].item() if valid[i, 0] else None,
                    power_min[i].item(), speed_min[i].item(), bounds[i, 0].item(),
                )
    return checks, trim_results


def endurance_summary(lines, all_rows, original_ranking, diagnostics):
    truth_rank = ranked_truth(all_rows.values(), "endurance_s")
    tier1_truth_rank = ranked_truth(all_rows.values(), "endurance_s", tier1=True)
    both = [row for row in tier1_truth_rank if pack_screen(row["truth"])]
    over = [row for row in truth_rank if row["truth"]["endurance_s"] >= LONG_ENDURANCE_S]
    original_over = [row for row in all_rows.values() if finite(row["original"]["endurance_s"])
                     and row["original"]["endurance_s"] >= LONG_ENDURANCE_S]
    best = []
    for name, ranking in (("Truth polar", truth_rank), ("Truth Tier 1", tier1_truth_rank),
                          ("Truth Tier 1 plus pack and balance screen", both)):
        if ranking:
            row = ranking[0]
            best.append((name, row["hash"], value(row["truth"]["endurance_s"] / SECONDS_PER_HOUR, ".2f")))
    lines.extend([
        "## Do the 14-hour results survive?", "",
        f"Designs with a nominal polar estimate of at least 14 h in the union number {len(original_over)} "
        f"on the surrogate and {len(over)} on truth. Among the truth designs at that duration, "
        f"{sum(row['truth']['tier1'] is True for row in over)} pass Tier 1 and "
        f"{sum(pack_screen(row['truth']) and row['truth']['tier1'] is True for row in over)} "
        "pass both Tier 1 and the existing build checks.", "",
    ])
    md_table(lines, ("Screen", "Highest-endurance hash", "Truth polar hours"), best)
    lines.extend([
        "The envelope descriptor divides nominal catalogue Wh by terminal electrical power required by the "
        "neutral-control, zero-sideslip polar. It omits moment balance, the stall-margin requirement and hotel "
        "loads, and uses a fixed nominal battery voltage. The powertrain map includes resistance and voltage "
        "cutoffs at that operating voltage. The duration uses the full nominal energy without a discharge/SOC "
        "curve, reserve, or a thermal mission model. Real loiter time needs those inputs and flight validation.",
        "",
        "The trim probe uses the existing constrained solver at the truth polar optimum and the existing "
        "envelope speed sweep plus the endpoints of the profile's test interval. It reports the best converged "
        "positive-power equilibrium inside that interval. Trim-only hours still use the full nominal battery "
        "energy and can describe a design that failed Tier 1 or battery packaging.", "",
    ])
    original_rank = rank_map([all_rows[row["hash"]] for row in original_ranking])
    report_rows = []
    for h, (energy, opt_watts, min_watts, min_speed, low) in diagnostics.items():
        row = all_rows[h]
        truth, original = row["truth"], row["original"]
        t_hr = truth["endurance_s"] / SECONDS_PER_HOUR
        opt_hours = energy / opt_watts if opt_watts else None
        trim_hours = energy / min_watts if finite(min_watts) else None
        report_rows.append((
            h, original_rank.get(h, "—"), row["cell"], f"{row['battery_series']}S{row['battery_parallel']}P",
            value(energy, ".1f"), value(original["endurance_s"] / SECONDS_PER_HOUR, ".2f")
            if finite(original["endurance_s"]) else "—", value(t_hr, ".2f"), value(energy / t_hr, ".1f"),
            value(truth["best_endurance_speed_m_s"]), value(low), value(opt_hours, ".2f"),
            value(min_speed) if trim_hours is not None else "—", value(trim_hours, ".2f"),
            label(truth["tier1"]), yes_no(truth["validity"]["battery_fits"]),
            yes_no(truth["validity"]["balance_ok"]), yes_no(original["uncertainty"]["ood"]),
            yes_no(row["low_reynolds"]), reasons(truth),
        ))
    md_table(lines, ("Hash", "Original endurance rank", "Catalogue cell", "Pack", "Nominal Wh",
                     "Surrogate h", "Truth polar h", "Truth polar W", "Truth polar m/s", "Low Tier 1 m/s",
                     "Trimmed h at polar speed", "Best trim m/s in interval", "Best trim h in interval",
                     "Truth Tier 1", "Pack fits", "Target balance", "OOD", "Low Re", "Failed checks"),
             sorted(report_rows, key=lambda row: (row[1] == "—", row[1], row[0])))
    for row in over:
        h, truth = row["hash"], row["truth"]
        failed = [f"{speed:.2f}" for speed, ok in zip(truth["trim"]["speed_m_s"], truth["trim"]["trim_ok"]) if not ok]
        lines.append(f"- `{h}` has truth polar endurance {truth['endurance_s'] / SECONDS_PER_HOUR:.2f} h, "
                     f"Tier 1 {label(truth['tier1']).lower()}, pack fit {yes_no(truth['validity']['battery_fits'])}, "
                     f"and target balance {yes_no(truth['validity']['balance_ok'])}."
                     + (f" Truth trim failed at {', '.join(failed)} m/s." if failed else ""))
    lines.extend(["", "A failed trim probe records the solver outcome at the requested speed and tolerances. "
                  "A below-margin equilibrium can still produce a trim-only duration. "
                  "[Endurance implementation](../../../runtime/envelope.py) · "
                  "[Component catalogue](../../../analytic/parts.json)", ""])


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(*, source, paired, data, checkpoint, output, count, device, argv):
    import torch

    rankings, total, eligible = select_rankings(source, count)
    selected = union(rankings)
    if not selected:
        raise ValueError("no eligible, finite Tier 1 designs in the input profiles")
    if output.suffix.lower() != ".md":
        raise ValueError("the report output must be a Markdown file")
    if output.resolve() in {path.with_suffix(".md").resolve() for path in (source, paired)}:
        raise ValueError("the output must differ from the existing profile summaries")
    all_rows = load_pairs(source, paired, selected, checkpoint, data)
    meta = json.loads((data / "run.json").read_text())
    if meta["total"] != len(all_rows):
        raise ValueError("truth run manifest disagrees with the selected cohort size")
    threshold = torch.load(checkpoint, map_location="cpu", weights_only=True)
    spread, distance = (float(threshold[f"{key}_threshold"]) for key in ("spread", "distance"))
    del threshold
    truth_endurance = ranked_truth(all_rows.values(), "endurance_s")
    truth_pass = ranked_truth(all_rows.values(), "endurance_s", tier1=True)
    truth_build = [row for row in truth_pass if pack_screen(row["truth"])]
    original_endurance = rankings["endurance_s"]
    focus = {row["hash"] for row in original_endurance[:OUTLIER_COUNT]
             if finite(all_rows[row["hash"]]["truth"]["endurance_s"])}
    focus.update(row["hash"] for row in truth_endurance if row["truth"]["endurance_s"] >= LONG_ENDURANCE_S)
    focus.update(ranking[0]["hash"] for ranking in (truth_endurance, truth_pass, truth_build) if ranking)
    attached, diagnostics = truth_diagnostics(data, all_rows, focus, device)
    tiers = Counter(row["truth"]["tier1"] for row in all_rows.values())
    finite_shards = sum(row["truth"]["validity"]["numerical"] is True for row in all_rows.values())
    original_origins = Counter(row["input_origin"] for row in selected.values())
    command = shlex.join((sys.executable, "-m", MODULE, *argv))
    lines = [
        "# Top design truth check", "",
        f"Of {total:,} input profiles, {eligible:,} pass the original surrogate Tier 1 check. "
        f"The top {count} finite scores per metric overlap by "
        f"{sum(map(len, rankings.values())) - len(selected)} designs. The union contains **{len(selected)}** "
        f"designs ({original_origins['o7_index']} indexed, {original_origins['fresh_global']} fresh) with "
        f"**{tiers[True]} truth Tier 1 passes**, {tiers[False]} failures and {tiers[None]} unevaluated.", "",
        "All rank comparisons use only this regenerated union. Truth rank (all) includes any finite truth "
        "descriptor. Truth Tier 1 rank (cohort) uses the original top cohort for that metric. Truth Tier 1 rank "
        "(union) includes qualifying designs selected by either metric. A dash indicates no applicable rank. "
        "Ties use the design hash.", "",
        "Errors use the original surrogate minus truth, with finite pairs as the denominator. "
        "Maximum L/D and stall use the neutral-control polar. A stall below the grid uses the lift at the "
        "lowest aero knot. Static margin is compared in percentage points of mean aerodynamic chord, at the "
        "central aero knot. Each deck solves battery placement with its own neutral point.",
        "",
        "Profile Tier 1 uses the baseline's covered speed interval and the closed-loop step test. "
        "The pack and balance screen in the tables requires battery fit, target balance, MTOW, "
        "structural and powertrain compatibility. Profile Tier 1 can pass on a deck whose mass model places "
        "an oversized battery at the bay midpoint.", "",
        f"The checkpoint flags OOD when normalized ensemble spread exceeds {spread:.5g} or geometry distance "
        f"exceeds {distance:.5g}. Both thresholds are validation P95 values from `surrogate/train.py`. "
        "The outlier tables show the original surrogate uncertainty and low-Reynolds warnings from the "
        "truth generator. Distance is averaged over the five nearest normalized-geometry landmarks. "
        "Ensemble spread describes disagreement in table coefficients.",
        "",
    ]
    endurance_summary(lines, all_rows, original_endurance, diagnostics)
    for metric, cohort in rankings.items():
        summarize_ranking(lines, metric, cohort, all_rows)
    rerank_disagreements = sum(row["surrogate"]["tier1"] != row["original"]["tier1"] for row in all_rows.values())
    drift = []
    for key, (description, _) in DESCRIPTORS.items():
        differences = errors(all_rows.values(), key, left="original", right="surrogate")
        drift.append(f"{description} {value(max((abs(delta) for _, delta in differences), default=None))}")
    full = sum(row["sanity_pass"] is True for row in all_rows.values())
    low_re = sum(row["low_reynolds"] is True for row in all_rows.values())
    failed_gate = {}
    for i, name in enumerate(BIT_FIELDS):
        bit = 1 << i
        if bit & GATE_MASK:
            failures = sum(bool(row["flags"] & bit) for row in all_rows.values())
            if failures:
                failed_gate[name.replace("_", " ")] = failures
    timings = [json.loads(path.read_text()) for path in sorted(data.glob("timing_*.json"))]
    wall = sum(timing["wall_seconds"] for timing in timings)
    workers = {timing["workers"] for timing in timings}
    original_meta = pq.read_schema(source).metadata or {}
    fresh_seed = original_meta.get(b"fresh_seed", b"").decode()
    payload_mass = original_meta.get(b"fresh_payload_mass_kg", b"").decode()
    payload_x = original_meta.get(b"fresh_payload_x_m", b"").decode()
    lines.extend([
        "## Provenance and limitations", "",
        f"Base commit `{meta['commit']}`. Generator `{meta['generator_version']}`, O7 source hash "
        f"`{meta['code_hash']}`, raw queue SHA-256 `{meta['queue_sha256']}`.", "",
        f"Original ranking `{source}`, SHA-256 `{fingerprint(source)}`.", "",
        f"Checkpoint `{checkpoint}`, SHA-256 `{fingerprint(checkpoint)}`.", "",
        f"Truth run `{data}`. Paired profiles `{paired}`.", "",
        f"The surrogate rerun changed {rerank_disagreements} Tier 1 decisions in the union. "
        f"Maximum absolute original-to-rerun descriptor differences were {', '.join(drift)}.", "",
        f"{finite_shards}/{len(all_rows)} truth profiles are numerically valid, "
        f"{full}/{len(all_rows)} pass full-grid generator sanity, and {sum(attached.values())}/{len(all_rows)} "
        f"pass with the M1 attached-alpha criterion, against the {GATE:.0%} M1 threshold. "
        f"{low_re}/{len(all_rows)} decks trigger the low-Reynolds warning at the lowest aero knot. "
        "All generated rows remain in the comparison. AeroBuildup is the reference model and has known "
        "flight-validation discrepancies, including clean-airframe drag. "
        "[Anchor review](../m0_gate_review.md)", "",
    ])
    if failed_gate:
        flag_counts = ", ".join(f"{name} {total}" for name, total in failed_gate.items())
        lines.extend([f"Full-grid generator sanity failures by check were {flag_counts}.", ""])
    if fresh_seed:
        lines.extend([f"Fresh Sobol seed `{fresh_seed}`, payload {payload_mass} kg at {payload_x} m aft of the nose.", ""])
    if timings:
        lines.extend([f"Truth generation took {wall:.2f} s across the recorded shard runs with worker "
                      f"counts {', '.join(map(str, sorted(workers)))}. "
                      f"The adjacent paired summary records profile time and the profiler flags.", ""])
    lines.extend(["## Reproduce the report", "", f"`{command}`", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, lambda handle: handle.write("\n".join(lines)))
    print(output, flush=True)
