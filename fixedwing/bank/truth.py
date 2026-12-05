"""Confirm offline banks against regenerated aerodynamic tables at their original density."""

import argparse
import json
from collections import Counter
from itertools import zip_longest
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from aerodeck import schema
from aerodeck.grammar import FIELD_INDEX, RAW_FIELDS, design_hash, layout_family, sample
from aerodeck.runtime import DeckBuilder
from aerodeck.surrogate.loss import derived
from aerodeck.truth.sanity import flag_bits
from aerodeck.validate.confirm import DEFAULT_CACHE, _cache_path, _cache_records, _table_batch

from .build import (
    DEFAULT_CHECKPOINT, DEFAULT_TRUST_REGION, DECK_GATES, DIAGNOSTIC_FIELDS, DT_S,
    GATE_VERSION, RK4_LIMIT, flight_diagnostics, gate_flags, load_builder, sha256,
    stop_counts, write_bank,
)

GATES = ("trusted", *DECK_GATES)
DERIVATIVES = ("Cm_alpha", "Cn_beta", "Cl_beta")
MODES = ("overall", "short_period", "dutch_roll", "roll", "spiral", "coupled_roll_spiral")
TABLES = ("static", "rates", "controls", "mask", "refs")
AUDIT_VERSION = 2  # v0.3 gates and diagnostics. Use new shards with the shared table cache.


def cached_batch(raw, cache, pool):
    hashes = design_hash(raw.numpy())
    records, hits = _cache_records(raw, hashes, cache, pool)
    return [records[key] for key in hashes], torch.tensor([hits[key] for key in hashes], dtype=torch.bool)


def aero_signs(aero):
    quantities = derived(aero)
    return torch.stack([quantities[key] for key in DERIVATIVES], dim=-1)


def evaluate(raw, records, cache_hits, rho, builder, truth_builder, surrogate_flags, surrogate_trust):
    count = len(raw)
    truth_flags = torch.zeros((count, len(DECK_GATES)), dtype=torch.bool)
    tier2 = {}
    speeds = None
    tables = {}
    diagnostics = {
        "up_stop": torch.zeros(count, dtype=torch.int8), "down_stop": torch.zeros(count, dtype=torch.int8),
    }
    paired_signs = torch.zeros((count, len(schema.V_MS), len(DERIVATIVES)), dtype=torch.bool)
    sign_ok = torch.zeros_like(paired_signs)
    generator_flags = torch.full((count,), flag_bits(dict.fromkeys(
        ("finite", "symmetry", "aileron_sign", "elevator_sign", "lift_slope", "smoothness"), False
    ) | {"generator_error": True}), dtype=torch.int16)
    usable = []
    for i, record in enumerate(records):
        if "flags" in record:
            generator_flags[i] = flag_bits(record["flags"])
            if record["flags"]["finite"]:
                usable.append(i)
    if usable:
        raw_usable = raw[usable]
        aero = {key: torch.stack([records[i]["tables"][key] for i in usable]) for key in TABLES}
        truth = truth_builder.build_from_tables(
            raw_usable, aero, rho=rho, with_controller=True, with_step_test=True,
        )
        truth_flags[usable] = gate_flags(truth)[:, 1:].cpu()  # Trust is the surrogate's gate.
        speeds = torch.full((count, truth.trim.speed.shape[1]), torch.nan)
        speeds[usable] = truth.trim.speed.cpu()
        for key, field in flight_diagnostics(truth).items():
            fill = torch.nan if field.is_floating_point() else 0
            diagnostics[key] = torch.full((count, *field.shape[1:]), fill, dtype=field.dtype)
            diagnostics[key][usable] = field
        passing = (truth_flags.all(1) & surrogate_flags.all(1) & surrogate_trust)[usable]
        if bool(passing.any()):
            tables = {key: field[passing] for key, field in aero.items()}
        levels = {"overall": truth.labels["tier2"], **truth.labels["tier2_modes"]}
        for mode in MODES:
            tier2[mode] = torch.zeros_like(speeds, dtype=torch.int8)
            tier2[mode][usable] = levels[mode].to(device="cpu", dtype=torch.int8)
        surrogate = builder.build(raw_usable, derive_quantities=False)
        predicted_slopes = aero_signs({"static": surrogate.static, "controls": surrogate.controls})
        truth_slopes = aero_signs({"static": truth.static, "controls": truth.controls})
        paired_signs[usable] = (predicted_slopes.isfinite() & truth_slopes.isfinite()).cpu()
        sign_ok[usable] = (predicted_slopes.sign() == truth_slopes.sign()).cpu() & paired_signs[usable]

    families = layout_family(raw.numpy())
    return {
        "truth_flags": truth_flags, "surrogate_flags": surrogate_flags,
        "surrogate_trust": surrogate_trust, "truth_tier2_modes": tier2,
        "truth_trim_speed_m_s": speeds, "paired_signs": paired_signs, "sign_ok": sign_ok,
        "generator_flags": generator_flags, "errors": [record.get("error", "") for record in records],
        "truth_diagnostics": diagnostics, "passing_tables": tables, "cache_hits": cache_hits,
        "no_fin": raw[:, FIELD_INDEX["fin_count"]] == 0,
        "no_vertical_surface": (raw[:, FIELD_INDEX["fin_count"]] == 0)
        & torch.tensor([family != "v-tail" for family in families], dtype=torch.bool),
    }


def report_rows(data, rows):
    truth_flags = data["truth_flags"][rows]
    surrogate_flags = data["surrogate_flags"][rows]
    truth_tier1 = truth_flags[:, 0]
    keep = truth_flags.all(1) & surrogate_flags.all(1) & data["surrogate_trust"][rows]
    errors = Counter(data["errors"][i] for i in rows if data["errors"][i])
    return {
        "designs_in": len(rows), "truth_tier1": truth_tier1.sum().item(),
        "surrogate_tier1_truth_fail": (surrogate_flags[:, 0] & ~truth_tier1).sum().item(),
        "truth_full_gate": truth_flags.all(1).sum().item(), "both_full_gate": keep.sum().item(),
        "no_fin_in": data["no_fin"][rows].sum().item(),
        "no_fin_kept": (data["no_fin"][rows] & keep).sum().item(),
        "no_vertical_surface_in": data["no_vertical_surface"][rows].sum().item(),
        "no_vertical_surface_kept": (data["no_vertical_surface"][rows] & keep).sum().item(),
        "truth_gate_passes": dict(zip(DECK_GATES, truth_flags.sum(0).tolist(), strict=True)),
        "sign_matches": dict(zip(DERIVATIVES, data["sign_ok"][rows].sum((0, 1)).tolist(), strict=True)),
        "sign_pairs": dict(zip(DERIVATIVES, data["paired_signs"][rows].sum((0, 1)).tolist(), strict=True)),
        "generator_errors": dict(errors), "cache_hits": int(data["cache_hits"][rows].sum()),
        "up_stop": stop_counts(data["truth_diagnostics"]["up_stop"][rows]),
        "down_stop": stop_counts(data["truth_diagnostics"]["down_stop"][rows]),
    }


def summarize(data, families, order):
    layouts = dict.fromkeys(families)
    return {
        family: report_rows(data, [i for i in order if families[i] == family])
        for family in sorted(layouts)
    }


def sample_order(families, seed, size):
    rng = np.random.default_rng(seed)
    by_family = {}
    for index, family in enumerate(families):
        by_family.setdefault(family, []).append(index)
    picked = []
    for _, indices in sorted(by_family.items()):
        picked.extend(rng.choice(indices, min(size, len(indices)), replace=False).tolist())
    rng.shuffle(picked)
    return picked


def round_robin_order(families, seed, deferred):
    rng = np.random.default_rng(seed)
    by_family = {}
    for index, family in enumerate(families):
        by_family.setdefault(family, []).append(index)
    first, last = [], []
    for family, rows in sorted(by_family.items()):
        queues = last if family in deferred else first
        queues.append(rng.permutation(rows).tolist())
    return [
        row for queues in (first, last)
        for turn in zip_longest(*queues) for row in turn if row is not None
    ]


def merge(parts):
    result = {}
    for key, value in parts[0].items():
        values = [part[key] for part in parts]
        if key == "truth_tier2_modes":
            modes = {mode: [value[mode] if mode in value else torch.zeros(
                (len(part["truth_flags"]), next(p[mode] for p in values if mode in p).shape[1]), dtype=torch.int8
            ) for part, value in zip(parts, values, strict=True)] for mode in MODES if any(mode in v for v in values)}
            result[key] = {mode: torch.cat(chunks) for mode, chunks in modes.items()}
        elif key == "truth_diagnostics":
            result[key] = {}
            for field in DIAGNOSTIC_FIELDS:
                known = next((value[field] for value in values if field in value), None)
                if known is None:
                    continue
                fill = torch.nan if known.is_floating_point() else 0
                result[key][field] = torch.cat([
                    value[field] if field in value else torch.full(
                        (len(part["truth_flags"]), *known.shape[1:]), fill, dtype=known.dtype)
                    for part, value in zip(parts, values, strict=True)
                ])
        elif key == "passing_tables":
            result[key] = _table_batch([value for value in values if value])
        elif key == "truth_trim_speed_m_s":
            known = next((value for value in values if value is not None), None)
            result[key] = None if known is None else torch.cat([
                value if value is not None else torch.full((len(part["truth_flags"]), known.shape[1]), torch.nan)
                for part, value in zip(parts, values, strict=True)
            ])
        elif isinstance(value, torch.Tensor):
            result[key] = torch.cat(values)
        else:
            result[key] = [item for items in values for item in items]
    return result


def save_confirmed(path, bank, data, order, summary, input_digest):
    accepted = data["truth_flags"].all(1) & data["surrogate_flags"].all(1) & data["surrogate_trust"]
    inverse = torch.tensor(order, dtype=torch.long).argsort()
    take = inverse[accepted[inverse]]
    rows = [order[i] for i in take.tolist()]
    if not rows:
        return 0
    result = dict(bank)
    for key in ("design_hash", "layout_family"):
        result[key] = [bank[key][i] for i in rows]
    # Shards hold tables in acceptance order; the published artifact follows source order.
    table_index = accepted.long().cumsum(0)[take] - 1
    result.update(
        raw=bank["raw"][rows],
        gate_flags={key: value[rows] for key, value in bank["gate_flags"].items()},
        truth_gate_flags=dict(zip(DECK_GATES, data["truth_flags"][take].T.contiguous(), strict=True)),
        truth_trim_speed_m_s=data["truth_trim_speed_m_s"][take],
        truth_tier2_modes={key: value[take] for key, value in data["truth_tier2_modes"].items()},
        truth_generator_flags=data["generator_flags"][take],
        diagnostics={key: value[rows] for key, value in bank.get("diagnostics", {}).items()},
        truth_diagnostics={key: value[take] for key, value in data["truth_diagnostics"].items()},
        truth_tables={key: value[table_index] for key, value in data["passing_tables"].items()},
        rows_checked=len(order),
        complete=len(order) == len(bank["raw"]),
        truth={"source_sha256": input_digest, "generator_version": schema.GENERATOR_VERSION,
               "handling_qualities": "MIL-F-8785C Class I Category B", "by_layout": summary},
    )
    write_bank(result, path)
    return len(rows)


def write_summary(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_progress(work, bank_identity, source_size):
    manifest = work / "manifest.json"
    identity = dict(bank_identity, audit_version=AUDIT_VERSION)
    shards = sorted(work.glob("rows-*.pt"))
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous != identity:
            raise ValueError(f"{manifest} describes incompatible per-row results")
    elif shards:
        raise ValueError(f"Missing manifest for existing audit shards in {work}")

    rows, parts, seen = [], [], set()
    for path in shards:
        shard = torch.load(path, map_location="cpu", weights_only=True)
        indices, data = shard["rows"], shard["data"]
        unique = set(indices)
        if (path.name != f"rows-{len(rows):08d}.pt" or not indices
                or len(indices) != len(data["truth_flags"]) or len(unique) != len(indices)
                or min(indices) < 0 or max(indices) >= source_size or not seen.isdisjoint(unique)):
            raise ValueError(f"{path} has invalid or duplicate row indices")
        rows.extend(indices)
        parts.append(data)
        seen.update(unique)
    write_summary(manifest, identity)
    return rows, parts, seen


def publish(path, work, bank, parts, rows, input_digest):
    data = merge(parts)
    summary = summarize(data, [bank["layout_family"][i] for i in rows], range(len(rows)))
    kept = save_confirmed(path, bank, data, rows, summary, input_digest)
    write_summary(work / "progress.json", summary)
    if len(rows) == len(bank["raw"]):
        write_summary(work / "full.json", summary)
        if not kept:
            raise RuntimeError("No designs passed both banks' gates")
    return kept


def confirm(args, builder, truth_builder, checkpoint_digest, trust_digest, cache, pool):
    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    input_digest = sha256(args.bank)
    if (tuple(bank["raw_fields"]) != tuple(RAW_FIELDS) or bank["checkpoint_sha256"] != checkpoint_digest
            or bank["trust_region_sha256"] != trust_digest or bank["dt_s"] != DT_S
            or bank["rk4_limit"] != RK4_LIMIT or bank.get("gate_version") != GATE_VERSION):
        raise ValueError("Bank schema, checkpoint, trust region, gate version or clock differs from this run")
    families = bank["layout_family"]
    raw = bank["raw"]
    source_flags = torch.stack([bank["gate_flags"][gate] for gate in GATES], dim=1)
    if not len(raw) or not source_flags.all() or design_hash(raw.numpy()) != bank["design_hash"]:
        raise ValueError("Expected a nonempty surrogate bank with verified row hashes and all gates passed")
    unknown = set(args.defer_layout).difference(families)
    if unknown:
        raise ValueError(f"Deferred layouts absent from source bank: {sorted(unknown)}")
    picked = sample_order(families, args.seed, args.sample_per_family)
    args.work.mkdir(parents=True, exist_ok=True)
    identity = dict(bank_sha256=input_digest, generator_version=schema.GENERATOR_VERSION,
                    rho=bank["rho"])
    started = perf_counter()
    checked, parts, seen = load_progress(args.work, identity, len(raw))
    if checked:
        print(f"Reusing {len(checked):,} checked designs", flush=True)
        if args.out is not None:
            publish(args.out, args.work, bank, parts, checked, input_digest)

    def check_rows(order):
        pending = [index for index in order if index not in seen]
        for start in range(0, len(pending), args.batch_size):
            rows = pending[start:start + args.batch_size]
            shard = args.work / f"rows-{len(checked):08d}.pt"
            batch = raw[rows]
            records, cache_hits = cached_batch(batch, cache, pool)
            data = evaluate(batch, records, cache_hits, bank["rho"], builder, truth_builder,
                            source_flags[rows, 1:], source_flags[rows, 0])
            write_bank({"rows": rows, "data": data}, shard)
            checked.extend(rows)
            seen.update(rows)
            parts.append(data)
            kept = ""
            if args.out is not None:
                count = publish(args.out, args.work, bank, parts, checked, input_digest)
                kept = f", {count:,} confirmed"
            total = len(raw) if args.out is not None else len(picked)
            done = len(checked) if args.out is not None else len(seen.intersection(picked))
            print(f"{done:,}/{total:,} designs checked{kept} in {perf_counter() - started:.1f}s",
                  flush=True)

    if args.out is None:
        check_rows(picked)
    else:
        # Gate round-robin from the first shard, and cover the deterministic sample
        # during that same pass for the audit report.
        check_rows(round_robin_order(families, args.seed, args.defer_layout))
    positions = {row: i for i, row in enumerate(checked)}
    write_summary(args.work / "sample.json",
                  summarize(merge(parts), [families[i] for i in checked], [positions[i] for i in picked]))


def gallery(args, builder, truth_builder, cache, pool):
    import pyarrow.parquet as pq

    profile = pq.ParquetFile(args.gallery_profile)
    metadata = profile.schema_arrow.metadata
    # Gallery report identifies this row by both Sobol index and raw hash.
    raw = sample(1, int(metadata[b"fresh_seed"]), "global", start=1187,
                 payload_mass=float(metadata[b"fresh_payload_mass_kg"]),
                 payload_x=float(metadata[b"fresh_payload_x_m"]))
    if design_hash(raw) != ["160aa490c23afc40"]:
        raise ValueError("Fresh Sobol row does not match the gallery's Highest endurance design hash")
    records, cache_hits = cached_batch(torch.from_numpy(raw), cache, pool)
    predicted = builder.build(raw, rho=args.gallery_rho, with_controller=True, with_step_test=True)
    flags = gate_flags(predicted).cpu()
    data = evaluate(torch.from_numpy(raw), records, cache_hits, args.gallery_rho, builder, truth_builder,
                    flags[:, 1:], flags[:, 0])
    report = {
        "design_hash": "160aa490c23afc40", "rho": args.gallery_rho,
        "surrogate": dict(zip(GATES, flags[0].tolist(), strict=True)),
        "truth": dict(zip(DECK_GATES, data["truth_flags"][0].tolist(), strict=True)),
        "fin_count": int(raw[0, FIELD_INDEX["fin_count"]]),
        "generator_flags": records[0].get("flags", records[0].get("error")),
    }
    args.work.mkdir(parents=True, exist_ok=True)
    write_summary(args.work / "gallery.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bank", type=Path)
    source.add_argument("--gallery-profile", type=Path)
    parser.add_argument("--gallery-rho", type=float)
    parser.add_argument("--out", type=Path, help="Save the joint bank after each shard. Omit for a sample only.")
    parser.add_argument("--work", required=True, type=Path, help="Resumable per-row audit and summaries")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=DEFAULT_TRUST_REGION)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=32, help="Truth workers, matching aether's 32 cores")
    parser.add_argument("--seed", type=int, default=0, help="Reproducible audit selection")
    parser.add_argument("--sample-per-family", type=int, default=50, help="Job D random audit size per layout")
    parser.add_argument("--batch-size", type=int, default=256, help="O7 truth shard size")
    parser.add_argument("--defer-layout", action="append", default=[], metavar="LAYOUT",
                        help="Check this layout after the other layouts during full confirmation. Repeatable.")
    args = parser.parse_args()
    if min(args.workers, args.sample_per_family, args.batch_size) < 1 or args.seed < 0:
        parser.error("Workers, sample and batch sizes must be positive and the seed must be nonnegative")
    if args.gallery_profile is not None and (args.gallery_rho is None or args.out is not None):
        parser.error("Gallery mode requires --gallery-rho and does not take --out")
    if args.out is not None and args.out.resolve() == args.bank.resolve():
        parser.error("--out must differ from the source --bank")
    cache = _cache_path(args.cache_dir)
    # Workers only call the CPU generator. Start them before initializing CUDA.
    with get_context("spawn").Pool(args.workers) as pool:
        builder, checkpoint_digest, trust_digest = load_builder(args)
        truth_builder = DeckBuilder(None, device=builder.device)
        if args.bank is not None:
            confirm(args, builder, truth_builder, checkpoint_digest, trust_digest, cache, pool)
        else:
            gallery(args, builder, truth_builder, cache, pool)


if __name__ == "__main__":
    main()
