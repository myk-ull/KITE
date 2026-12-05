"""Sample and gate a raw fixed-wing design bank offline (SIM §6.1)."""

import argparse
import json
import math
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from aerodeck.grammar import DESIGN_SPEC, RAW_FIELDS, design_hash, geometric_validity, layout_family, sample
from aerodeck.grammar.sampling import seed_bank
from aerodeck.runtime import DeckBuilder, TrustRegion
from aerodeck.runtime.builder import STEP_DIAGNOSTICS
from aerodeck.runtime.envelope import ENVELOPE_FIELDS, StopReason

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "aerodeck/checkpoints/deploy-all.pt"
DEFAULT_TRUST_REGION = ROOT / "aerodeck/validate/reports/production_v2/trust_region.json"
# SIM §5: 100 Hz physics clock and the specified RK4 negative real-axis bound.
DT_S = 0.01
RK4_LIMIT = 2.785
DECK_GATES = ("tier1", "lqr_ok", "valid", "battery_fits", "balance_ok", "rk4_ok")
GATE_VERSION = "aerodeck-9.1-9.3-sim-6.5"
DIAGNOSTIC_FIELDS = (*ENVELOPE_FIELDS, "trim_solver_failed", "closed_loop_ok", "step_test_attempted",
                     "step_test_ok", "step_test_outside", *STEP_DIAGNOSTICS)


def gate_flags(deck):
    return torch.stack((
        deck.trusted,
        deck.labels["tier1"],
        deck.labels["lqr_ok"].all(-1),
        deck.valid,
        deck.validity["battery_fits"],
        deck.balance_ok,
        deck.eigenvalues.abs().flatten(1).amax(-1) * DT_S <= RK4_LIMIT,
    ), dim=1)


def pass_rate(passed, evaluated):
    return {"passed": passed, "evaluated": evaluated, "rate": passed / evaluated if evaluated else None}


def local_variants(local, seed_rows, parents, region, rng):
    """Transfer the grammar's local perturbations to promising rows from each layout."""
    groups = list(parents.values())
    base = np.empty_like(local)
    for i, (_, rows) in enumerate(groups):
        slots = base[i::len(groups)]
        slots[:] = rows[rng.integers(len(rows), size=len(slots))]
    # Preserve the parent topology and catalogue selections, as the local grammar does.
    preserve = np.array([field.kind != "continuous" or field.group == "mission" for field in DESIGN_SPEC])
    presence = np.array([field.name == "second_area_ratio" or (
        field.group == "controls" and field.name.endswith("_chord")
    ) for field in DESIGN_SPEC])
    offset = np.where(preserve | (presence & (base == 0)), 0, local - seed_rows)
    # A convex fraction of a stock local offset stays within the sampler's perturbation scale.
    weight = rng.random((len(base), 1), dtype=np.float32)
    lo, hi = np.asarray(region.bounds, dtype=np.float32).T
    candidates = np.clip(base + weight * offset, lo, hi)
    ok, _ = geometric_validity(candidates)
    return candidates[ok]


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_builder(args):
    trust_region = TrustRegion.from_json(args.trust_region)
    builder = DeckBuilder(args.checkpoint, device=args.device, trust_region=trust_region)
    checkpoint_digest = trust_region.checkpoint_sha256  # Verified by DeckBuilder when present.
    # SIM H5: use float32 matmul without TF32 rounding for gating.
    torch.backends.cuda.matmul.allow_tf32 = False
    return builder, checkpoint_digest or sha256(args.checkpoint), sha256(args.trust_region)


def write_bank(bank, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(bank, tmp)
    tmp.replace(path)
    print(f"Wrote {path} ({path.stat().st_size:,} bytes)", flush=True)


def build_bank(args):
    builder, checkpoint_digest, trust_digest = load_builder(args)
    trust_region = builder.trust_region
    gate_names = ("trusted", *DECK_GATES)
    families = trust_region.allowed_layouts
    drawn, trusted, accepted = Counter(), Counter(), Counter()
    phases = {phase: Counter(proposed=0, trusted=0, accepted=0)
              for phase in ("seed", "local", "global", "local_variant")}
    gate_totals = Counter()
    hashes = set()
    raw_chunks, flag_chunks, diagnostic_chunks = [], [], []
    parents = {}
    rng = np.random.default_rng(args.seed)
    build_seconds = 0.0
    started = perf_counter()

    def evaluate_phase(phase, raw):
        nonlocal build_seconds
        proposed_families = layout_family(raw)
        drawn.update(proposed_families)
        phases[phase]["proposed"] += len(raw)
        if not len(raw):
            return
        proposals = torch.as_tensor(raw, device=builder.device)
        trust_mask, _ = builder.assess_trust(proposals)
        geometry, _ = geometric_validity(raw)
        trust_mask &= torch.as_tensor(geometry, device=builder.device)
        trust_host = trust_mask.cpu().numpy()
        trusted_families = np.asarray(proposed_families)[trust_host]
        trusted_raw = raw[trust_host]
        trusted.update(trusted_families)
        phases[phase]["trusted"] += len(trusted_families)
        if not len(trusted_families):
            return

        build_started = perf_counter()
        deck = builder.build(proposals[trust_mask], rho=args.rho, with_controller=True, with_step_test=True)
        flags = gate_flags(deck).cpu()
        build_seconds += perf_counter() - build_started
        gate_totals.update(dict(zip(gate_names, flags.sum(0).tolist(), strict=True)))
        if not flags[:, 0].all():
            raise RuntimeError("trust prefilter and the deck's trust flags disagree")

        # Rank parents by progress through the continuation and nonlinear gate.
        # These ranks only steer proposals. The saved rows still pass every gate.
        rank = torch.stack((flags.all(1).to(builder.device), deck.labels["tier1"], deck.labels["tier1_linear"],
                            deck.descriptors["envelope_covered"], deck.trim.ok.sum(-1), deck.balance_ok), 1)
        rank = rank.cpu().numpy()
        for family in dict.fromkeys(trusted_families):
            mask = trusted_families == family
            family_ranks = rank[mask]
            best = max(map(tuple, family_ranks))
            if family not in parents or best >= parents[family][0]:
                rows = trusted_raw[mask][(family_ranks == best).all(-1)]
                if family in parents and best == parents[family][0]:
                    rows = np.concatenate((parents[family][1], rows))
                parents[family] = best, rows

        keep = flags.all(1)
        passing = trusted_raw[keep.numpy()]
        passing_hashes = design_hash(passing)
        passing_families = layout_family(passing)
        unique = []
        for i, (key, family) in enumerate(zip(passing_hashes, passing_families, strict=True)):
            if key not in hashes:
                hashes.add(key)
                accepted[family] += 1
                phases[phase]["accepted"] += 1
                unique.append(i)
        if unique:
            raw_chunks.append(torch.from_numpy(passing[unique]))
            flag_chunks.append(flags[keep][unique])
            diagnostic_chunks.append({key: field[keep][unique] for key, field in flight_diagnostics(deck).items()})

    evaluate_phase("seed", sample(len(seed_bank()), args.seed, "seed"))
    start = 0
    while start == 0 or perf_counter() - started < args.seconds:
        local = sample(args.batch_size, args.seed, "local", start=start)
        evaluate_phase("local", local)
        evaluate_phase("global", sample(args.batch_size, args.seed, "global", start=start))
        if parents:
            corresponding_seeds = sample(args.batch_size, args.seed, "seed", start=start)
            evaluate_phase("local_variant", local_variants(local, corresponding_seeds, parents, trust_region, rng))
        start += args.batch_size
        print(f"{perf_counter() - started:.1f}s | {drawn.total():,} proposed | "
              f"{trusted.total():,} trusted | {accepted.total():,} accepted | {dict(accepted)}", flush=True)

    summary = {
        "proposed": drawn.total(),
        "trusted": trusted.total(),
        "accepted": accepted.total(),
        "by_layout": {
            family: {"proposed": drawn[family], "trusted": trusted[family], "accepted": accepted[family]}
            for family in dict.fromkeys((*families, *drawn))
        },
        "by_phase": {phase: dict(counts) for phase, counts in phases.items()},
        "gate_pass_rates": {
            "trusted": pass_rate(trusted.total(), drawn.total()),
            **{gate: pass_rate(gate_totals[gate], trusted.total()) for gate in DECK_GATES},
            "all": pass_rate(accepted.total(), drawn.total()),
        },
        "sampling_seconds": perf_counter() - started,
        "trusted_build_seconds": build_seconds,
    }
    print(json.dumps(summary, indent=2), flush=True)
    if accepted.total() < args.min_designs:
        raise RuntimeError(f"only {accepted.total()} designs passed, short of --min-designs={args.min_designs}")

    raw = torch.cat(raw_chunks)
    flags = torch.cat(flag_chunks)
    bank = {
        "raw": raw,
        "raw_fields": list(RAW_FIELDS),
        "design_hash": design_hash(raw.numpy()),
        "layout_family": layout_family(raw.numpy()),
        "gate_flags": {gate: flags[:, i].clone() for i, gate in enumerate(gate_names)},
        "diagnostics": {key: torch.cat([part[key] for part in diagnostic_chunks]) for key in diagnostic_chunks[0]},
        "rho": args.rho,
        "gate_version": GATE_VERSION,
        "checkpoint_sha256": checkpoint_digest,
        "trust_region_sha256": trust_digest,
        "dt_s": DT_S,
        "rk4_limit": RK4_LIMIT,
        "sampling": {"seed": args.seed, "batch_size": args.batch_size, "budget_seconds": args.seconds},
        "summary": summary,
    }
    write_bank(bank, args.out)


def flight_diagnostics(deck):
    return ({key: deck.descriptors[key].cpu() for key in ENVELOPE_FIELDS}
            | {key: deck.labels[key].cpu() for key in DIAGNOSTIC_FIELDS if key in deck.labels}
            | {"trim_solver_failed": deck.trim.solver_failed.cpu()})


def stop_counts(codes):
    return dict(Counter(StopReason(code).name.lower() for code in codes.tolist()))


def regate(args):
    """Apply current trust, geometry and flight gates to the exact source rows."""
    bank = torch.load(args.regate_from, map_location="cpu", weights_only=True)
    builder, checkpoint_digest, trust_digest = load_builder(args)
    raw = bank["raw"]
    hashes = design_hash(raw.numpy())
    families = layout_family(raw.numpy())
    if (bank["raw_fields"] != list(RAW_FIELDS) or bank["checkpoint_sha256"] != checkpoint_digest
            or hashes != bank["design_hash"] or families != bank["layout_family"] or bank["rho"] != args.rho):
        raise ValueError("source bank must match its density, design schema, row identities and checkpoint")

    gate_names = ("trusted", *DECK_GATES)
    flags = torch.zeros((len(raw), len(gate_names)), dtype=torch.bool)
    geometry, _ = geometric_validity(raw.numpy())
    allowed = set(builder.trust_region.allowed_layouts)
    eligible = torch.tensor([family in allowed for family in families]) & torch.from_numpy(geometry)
    diagnostics = {}
    started = perf_counter()
    for batch in eligible.nonzero().flatten().split(args.batch_size):
        if not len(batch):
            continue
        trust, _ = builder.assess_trust(raw[batch])
        rows = batch[trust.cpu()]
        if not len(rows):
            continue
        deck = builder.build(raw[rows], rho=args.rho, with_controller=True, with_step_test=True)
        flags[rows] = gate_flags(deck).cpu()
        for key, field in flight_diagnostics(deck).items():
            if key not in diagnostics:
                fill = torch.nan if field.is_floating_point() else 0
                diagnostics[key] = torch.full((len(raw), *field.shape[1:]), fill, dtype=field.dtype)
            diagnostics[key][rows] = field
        print(f"Through source row {batch[-1] + 1:,}/{len(raw):,}; "
              f"{int(flags.all(1).sum()):,} passed in {perf_counter() - started:.1f}s", flush=True)

    keep = flags.all(1)
    kept = raw[keep]
    if not len(kept):
        raise RuntimeError("no source design passed the current gates")
    counts = {}
    for family in sorted(set(families)):
        matching = torch.tensor([name == family for name in families])
        counts[family] = {"before": int(matching.sum()), "after": int((keep & matching).sum()),
                          "evaluated": int((flags[:, 0] & matching).sum()),
                          "up_stop": stop_counts(diagnostics["up_stop"][matching]),
                          "down_stop": stop_counts(diagnostics["down_stop"][matching])}
    summary = {
        "source_sha256": sha256(args.regate_from), "source_rows": len(raw), "accepted": len(kept),
        "seconds": perf_counter() - started, "by_layout": counts,
        "up_stop": stop_counts(diagnostics["up_stop"]), "down_stop": stop_counts(diagnostics["down_stop"]),
        "gate_pass_rates": {key: pass_rate(int(flag.sum()), len(raw))
                            for key, flag in zip(gate_names, flags.T, strict=True)},
    }
    result = {
        **{key: bank[key] for key in ("raw_fields", "rho", "sampling")},
        "raw": kept, "design_hash": design_hash(kept.numpy()), "layout_family": layout_family(kept.numpy()),
        "gate_flags": dict(zip(gate_names, flags[keep].T.contiguous(), strict=True)),
        "diagnostics": {key: value[keep] for key, value in diagnostics.items()},
        "gate_version": GATE_VERSION, "checkpoint_sha256": checkpoint_digest,
        "trust_region_sha256": trust_digest, "dt_s": DT_S, "rk4_limit": RK4_LIMIT, "summary": summary,
    }
    write_bank(result, args.out)
    print(json.dumps(summary, indent=2), flush=True)


def fill_layouts(args):
    """Re-gate candidates for missing layouts from a bank at another density."""
    bank = torch.load(args.out, map_location="cpu", weights_only=True)
    donor = torch.load(args.fill_layouts_from, map_location="cpu", weights_only=True)
    builder, checkpoint_digest, trust_digest = load_builder(args)
    for artifact in (bank, donor):
        if (artifact["raw_fields"] != list(RAW_FIELDS) or artifact["checkpoint_sha256"] != checkpoint_digest
                or artifact["trust_region_sha256"] != trust_digest or artifact["dt_s"] != DT_S
                or artifact["rk4_limit"] != RK4_LIMIT or artifact.get("gate_version") != GATE_VERSION):
            raise ValueError("both banks must use the current design schema, checkpoint, trust region and RK4 gate")
    if bank["rho"] != args.rho:
        raise ValueError("--rho must match the receiving bank")
    if "by_phase" not in bank["summary"]:
        raise ValueError("--fill-layouts-from requires a receiving bank created by the sampler")
    missing = set(donor["layout_family"]) - set(bank["layout_family"])
    rows = [i for i, family in enumerate(donor["layout_family"]) if family in missing]
    if not rows:
        print("The receiving bank already represents every layout in the donor bank.")
        return

    raw = donor["raw"][rows]
    started = perf_counter()
    flag_parts, diagnostic_parts = [], []
    for batch in raw.split(args.batch_size):
        deck = builder.build(batch, rho=args.rho, with_controller=True, with_step_test=True)
        flag_parts.append(gate_flags(deck).cpu())
        diagnostic_parts.append(flight_diagnostics(deck))
    flags = torch.cat(flag_parts)
    elapsed = perf_counter() - started
    trusted = flags[:, 0]
    keep = flags.all(1)
    kept = raw[keep]
    gate_names = ("trusted", *DECK_GATES)
    bank["raw"] = torch.cat((bank["raw"], kept))
    bank["design_hash"].extend(design_hash(kept.numpy()))
    bank["layout_family"].extend(layout_family(kept.numpy()))
    for i, gate in enumerate(gate_names):
        bank["gate_flags"][gate] = torch.cat((bank["gate_flags"][gate], flags[keep, i]))

    for key, value in bank["diagnostics"].items():
        new = torch.cat([part[key] for part in diagnostic_parts])
        bank["diagnostics"][key] = torch.cat((value, new[keep]))

    summary = bank["summary"]
    counts = {"proposed": len(raw), "trusted": trusted.sum().item(), "accepted": len(kept)}
    for key, count in counts.items():
        summary[key] += count
    phase = summary["by_phase"].setdefault("cross_density", {key: 0 for key in counts})
    for key, count in counts.items():
        phase[key] += count
    families = np.asarray([donor["layout_family"][i] for i in rows])
    for family in sorted(missing):
        mask = families == family
        by_layout = summary["by_layout"].setdefault(family, {key: 0 for key in counts})
        by_layout["proposed"] += int(mask.sum())
        by_layout["trusted"] += int((mask & trusted.numpy()).sum())
        by_layout["accepted"] += int((mask & keep.numpy()).sum())

    rates = summary["gate_pass_rates"]
    rates["trusted"] = pass_rate(summary["trusted"], summary["proposed"])
    for i, gate in enumerate(DECK_GATES, start=1):
        rates[gate] = pass_rate(rates[gate]["passed"] + flags[trusted, i].sum().item(), summary["trusted"])
    rates["all"] = pass_rate(summary["accepted"], summary["proposed"])
    summary.setdefault("cross_density", []).append({
        "source_sha256": sha256(args.fill_layouts_from), "source_rho": donor["rho"],
        "layouts": sorted(missing), "seconds": elapsed, **counts,
    })
    print(json.dumps(summary, indent=2), flush=True)
    write_bank(bank, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rho", type=float, required=True, help="Site air density in kg/m³")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=DEFAULT_TRUST_REGION)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--regate-from", type=Path, help="Re-gate existing designs at their stored density")
    source.add_argument("--fill-layouts-from", type=Path,
                        help="Extend an existing --out by re-gating designs of missing layouts from this bank")
    parser.add_argument("--seed", type=int, default=0, help="Same default seed as the grammar sampler")
    # Proposal batch size from production_v2/perf.md's 3090 throughput run.
    parser.add_argument("--batch-size", type=int, default=4096)
    # Time budget and minimum bank size are the hackathon bank build request.
    parser.add_argument("--seconds", type=float, default=600, help="Sampling budget, checked between rounds")
    parser.add_argument("--min-designs", type=int, default=256)
    args = parser.parse_args()
    if not (math.isfinite(args.rho) and args.rho > 0):
        parser.error("--rho must be finite and positive")
    if not (math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("--seconds must be finite and positive")
    if args.seed < 0 or min(args.batch_size, args.min_designs) < 1:
        parser.error("--seed must be nonnegative and --batch-size and --min-designs must be positive")
    if args.regate_from is not None:
        if args.regate_from.resolve() == args.out.resolve():
            parser.error("--regate-from must differ from --out")
        regate(args)
    elif args.fill_layouts_from is not None:
        fill_layouts(args)
    else:
        build_bank(args)


if __name__ == "__main__":
    main()
