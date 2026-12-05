"""Confirm offline banks against regenerated aerodynamic tables at their original density."""

import argparse
import json
from collections import Counter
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

from .build import (
    DEFAULT_CHECKPOINT, DEFAULT_TRUST_REGION, DECK_GATES, DT_S, RK4_LIMIT,
    gate_flags, load_builder, sha256, write_bank,
)

GATES = ("trusted", *DECK_GATES)
DERIVATIVES = ("Cm_alpha", "Cn_beta", "Cl_beta")
MODES = ("overall", "short_period", "dutch_roll", "roll", "spiral", "coupled_roll_spiral")
TABLES = ("static", "rates", "controls", "mask", "refs")


def generate(row):
    from aerodeck.truth.generator import generate as generate_tables

    try:
        return generate_tables(row), ""
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def aero_signs(aero):
    quantities = derived(aero)
    return torch.stack([quantities[key] for key in DERIVATIVES], dim=-1)


def evaluate(raw, generated, rho, builder, truth_builder, surrogate_flags, surrogate_trust):
    count = len(raw)
    truth_flags = torch.zeros((count, len(DECK_GATES)), dtype=torch.bool)
    tier2 = {}
    speeds = None
    paired_signs = torch.zeros((count, len(schema.V_MS), len(DERIVATIVES)), dtype=torch.bool)
    sign_ok = torch.zeros_like(paired_signs)
    generator_flags = torch.full((count,), flag_bits(dict.fromkeys(
        ("finite", "symmetry", "aileron_sign", "elevator_sign", "lift_slope", "smoothness"), False
    ) | {"generator_error": True}), dtype=torch.int16)
    usable = []
    for i, (record, _) in enumerate(generated):
        if record is not None:
            generator_flags[i] = flag_bits(record["flags"])
            if record["flags"]["finite"]:
                usable.append(i)
    if usable:
        raw_usable = raw[usable]
        aero = {key: np.stack([generated[i][0][key] for i in usable]) for key in TABLES}
        truth = truth_builder.build_from_tables(
            raw_usable, aero, rho=rho, with_controller=True, with_step_test=True,
        )
        truth_flags[usable] = gate_flags(truth)[:, 1:].cpu()  # Trust is the surrogate's gate.
        speeds = torch.full((count, truth.trim.speed.shape[1]), torch.nan)
        speeds[usable] = truth.trim.speed.cpu()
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
        "generator_flags": generator_flags, "errors": [error for _, error in generated],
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
        "generator_errors": dict(errors),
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


def merge(parts):
    result = {}
    for key, value in parts[0].items():
        values = [part[key] for part in parts]
        if key == "truth_tier2_modes":
            modes = {mode: [value[mode] if mode in value else torch.zeros(
                (len(part["truth_flags"]), next(p[mode] for p in values if mode in p).shape[1]), dtype=torch.int8
            ) for part, value in zip(parts, values, strict=True)] for mode in MODES if any(mode in v for v in values)}
            result[key] = {mode: torch.cat(chunks) for mode, chunks in modes.items()}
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
    inverse = torch.tensor(order).argsort()
    accepted = data["truth_flags"].all(1) & data["surrogate_flags"].all(1) & data["surrogate_trust"]
    take = inverse[accepted[inverse]]
    rows = [order[i] for i in take.tolist()]
    if not rows:
        raise RuntimeError("No designs passed both banks' gates")
    result = dict(bank)
    for key in ("design_hash", "layout_family"):
        result[key] = [bank[key][i] for i in rows]
    result.update(
        raw=bank["raw"][rows],
        gate_flags={key: value[rows] for key, value in bank["gate_flags"].items()},
        truth_gate_flags=dict(zip(DECK_GATES, data["truth_flags"][take].T.contiguous(), strict=True)),
        truth_trim_speed_m_s=data["truth_trim_speed_m_s"][take],
        truth_tier2_modes={key: value[take] for key, value in data["truth_tier2_modes"].items()},
        truth_generator_flags=data["generator_flags"][take],
        truth={"source_sha256": input_digest, "generator_version": schema.GENERATOR_VERSION,
               "handling_qualities": "MIL-F-8785C Class I Category B", "by_layout": summary},
    )
    write_bank(result, path)


def write_summary(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def confirm(args, builder, truth_builder, checkpoint_digest, trust_digest, pool):
    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    input_digest = sha256(args.bank)
    if (tuple(bank["raw_fields"]) != tuple(RAW_FIELDS) or bank["checkpoint_sha256"] != checkpoint_digest
            or bank["trust_region_sha256"] != trust_digest or bank["dt_s"] != DT_S
            or bank["rk4_limit"] != RK4_LIMIT):
        raise ValueError("Bank schema, checkpoint, trust region or clock differs from this run")
    families = bank["layout_family"]
    raw = bank["raw"]
    source_flags = torch.stack([bank["gate_flags"][gate] for gate in GATES], dim=1)
    if not len(raw) or not source_flags.all() or design_hash(raw.numpy()) != bank["design_hash"]:
        raise ValueError("Expected a nonempty surrogate bank with verified row hashes and all gates passed")
    picked = sample_order(families, args.seed, args.sample_per_family)
    order = picked
    if args.out is not None:
        sample_set = set(picked)
        order = picked + [index for index in range(len(raw)) if index not in sample_set]

    args.work.mkdir(parents=True, exist_ok=True)
    identity = dict(bank_sha256=input_digest, generator_version=schema.GENERATOR_VERSION,
                    workflow_sha256=sha256(Path(__file__)), sampling_seed=args.seed,
                    sample_per_family=args.sample_per_family, batch_size=args.batch_size, rho=bank["rho"])
    manifest = args.work / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"{manifest} describes a different run")
    write_summary(manifest, identity)
    started = perf_counter()
    parts = []
    # Complete the random sample first, then append the remaining rows in bank order.
    partitions = [picked, order[len(picked):]]
    for partition in partitions:
        for start in range(0, len(partition), args.batch_size):
            rows = partition[start:start + args.batch_size]
            shard = args.work / f"rows-{sum(len(part['truth_flags']) for part in parts):08d}.pt"
            if shard.exists():
                chunk = torch.load(shard, map_location="cpu", weights_only=True)
                if chunk["rows"] != rows:
                    raise ValueError(f"{shard} contains a different set of designs")
                data = chunk["data"]
            else:
                batch = raw[rows]
                generated = pool.map(generate, batch.numpy(), chunksize=1)
                data = evaluate(batch, generated, bank["rho"], builder, truth_builder,
                                source_flags[rows, 1:], source_flags[rows, 0])
                write_bank({"rows": rows, "data": data}, shard)
            parts.append(data)
            print(f"{sum(len(part['truth_flags']) for part in parts):,}/{len(order):,} designs "
                  f"in {perf_counter() - started:.1f}s", flush=True)
        if partition is picked:
            selected_families = [families[i] for i in picked]
            write_summary(args.work / "sample.json",
                          summarize(merge(parts), selected_families, range(len(picked))))
    if args.out is not None:
        data = merge(parts)
        summary = summarize(data, [families[i] for i in order], range(len(order)))
        write_summary(args.work / "full.json", summary)
        save_confirmed(args.out, bank, data, order, summary, input_digest)


def gallery(args, builder, truth_builder, pool):
    import pyarrow.parquet as pq

    profile = pq.ParquetFile(args.gallery_profile)
    metadata = profile.schema_arrow.metadata
    # Gallery report identifies this row by both Sobol index and raw hash.
    raw = sample(1, int(metadata[b"fresh_seed"]), "global", start=1187,
                 payload_mass=float(metadata[b"fresh_payload_mass_kg"]),
                 payload_x=float(metadata[b"fresh_payload_x_m"]))
    if design_hash(raw) != ["160aa490c23afc40"]:
        raise ValueError("Fresh Sobol row does not match the gallery's Highest endurance design hash")
    generated = pool.map(generate, raw)
    predicted = builder.build(raw, rho=args.gallery_rho, with_controller=True, with_step_test=True)
    flags = gate_flags(predicted).cpu()
    data = evaluate(torch.from_numpy(raw), generated, args.gallery_rho, builder, truth_builder,
                    flags[:, 1:], flags[:, 0])
    report = {
        "design_hash": "160aa490c23afc40", "rho": args.gallery_rho,
        "surrogate": dict(zip(GATES, flags[0].tolist(), strict=True)),
        "truth": dict(zip(DECK_GATES, data["truth_flags"][0].tolist(), strict=True)),
        "fin_count": int(raw[0, FIELD_INDEX["fin_count"]]),
        "generator_flags": generated[0][0]["flags"] if generated[0][0] is not None else generated[0][1],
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
    parser.add_argument("--out", type=Path, help="Save the full joint bank. Omit to run only the random sample.")
    parser.add_argument("--work", required=True, type=Path, help="Resumable per-row audit and summaries")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=DEFAULT_TRUST_REGION)
    parser.add_argument("--workers", type=int, default=32, help="Truth workers, matching aether's 32 cores")
    parser.add_argument("--seed", type=int, default=0, help="Reproducible audit selection")
    parser.add_argument("--sample-per-family", type=int, default=50, help="Job D random audit size per layout")
    parser.add_argument("--batch-size", type=int, default=256, help="O7 truth shard size")
    args = parser.parse_args()
    if min(args.workers, args.sample_per_family, args.batch_size) < 1 or args.seed < 0:
        parser.error("Workers, sample and batch sizes must be positive and the seed must be nonnegative")
    if args.gallery_profile is not None and (args.gallery_rho is None or args.out is not None):
        parser.error("Gallery mode requires --gallery-rho and does not take --out")
    # Workers only call the CPU generator. Start them before initializing CUDA.
    with get_context("spawn").Pool(args.workers) as pool:
        builder, checkpoint_digest, trust_digest = load_builder(args)
        truth_builder = DeckBuilder(None, device=builder.device)
        if args.bank is not None:
            confirm(args, builder, truth_builder, checkpoint_digest, trust_digest, pool)
        else:
            gallery(args, builder, truth_builder, pool)


if __name__ == "__main__":
    main()
