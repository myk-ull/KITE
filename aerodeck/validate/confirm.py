"""Offline truth gate for fixed-wing designs before RL or co-design use."""

import argparse
from contextlib import nullcontext
from fcntl import LOCK_EX, flock
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from aerodeck import schema
from aerodeck.grammar import N_RAW, RAW_FIELDS, design_hash, geometric_validity
from aerodeck.runtime import DeckBuilder
from aerodeck.runtime.envelope import ENVELOPE_FIELDS
from aerodeck.runtime.labels import density_margin, density_values

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "aerodeck/checkpoints/deploy-all.pt"
DEFAULT_TRUST_REGION = ROOT / "aerodeck/validate/reports/production_v2/trust_region.json"
DEFAULT_CACHE = ROOT / "runs/aerodeck-truth-cache"
# plan-sim.md §5: 100 Hz physics and the RK4 negative real-axis boundary.
DT_S, RK4_LIMIT = 0.01, 2.785
# Batch default follows the existing O7 truth shard size.
DEFAULT_BATCH_SIZE = 256
GATES = ("tier1", "lqr_ok", "valid", "battery_fits", "balance_ok", "rk4_ok")
DIAGNOSTICS = (*ENVELOPE_FIELDS, "trim_solver_failed", "closed_loop_ok", "step_test_attempted", "step_test_ok")
TABLE_SHAPES = {
    "static": schema.STATIC_SHAPE,
    "rates": schema.RATES_SHAPE,
    "controls": schema.CONTROLS_SHAPE,
    "mask": schema.MASK_SHAPE,
    "refs": (len(schema.REF_FIELDS),),
}


def _save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            torch.save(value, stream)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _ensure_tables(task):
    path, row = task
    # Keep the lock inode stable across concurrent callers. Saving in the worker
    # preserves its finished record even if the parent stops during another row.
    with (path.parent / "locks" / path.name).open("a") as lock:
        flock(lock, LOCK_EX)
        if path.is_file():
            return True
        from aerodeck.truth.generator import generate

        started = perf_counter()
        try:
            record = generate(row)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            _save({"raw": torch.from_numpy(row), "error": f"{type(exc).__name__}: {exc}",
                   "seconds": perf_counter() - started}, path)
        else:
            tables = {key: torch.from_numpy(record[key]) for key in TABLE_SHAPES}
            flags = {key: bool(value) for key, value in record["flags"].items()}
            _save({"raw": torch.from_numpy(row), "tables": tables, "flags": flags, "seconds": record["seconds"]}, path)
        return False


def _cache_records(raw, hashes, cache, pool):
    unique = {key: row.numpy() for key, row in zip(hashes, raw, strict=True)}
    tasks = [(cache / f"{key}.pt", row) for key, row in unique.items()]
    hits = map(_ensure_tables, tasks) if pool is None else pool.imap(_ensure_tables, tasks)
    cache_hits = dict(zip(unique, hits, strict=True))
    records = {key: torch.load(path, map_location="cpu", weights_only=True)
               for key, (path, _) in zip(unique, tasks, strict=True)}
    for key, row in zip(hashes, raw, strict=True):
        if not torch.equal(row, records[key]["raw"]):
            raise ValueError(f"truth cache raw vector differs for design {key}")
    return records, cache_hits


def _cache_path(cache_dir):
    cache = Path(cache_dir) / schema.SCHEMA_VERSION / schema.GENERATOR_VERSION
    (cache / "locks").mkdir(parents=True, exist_ok=True)
    return cache


def _table_batch(batches):
    if batches:
        return {key: torch.cat([tables[key] for tables in batches]) if len(batches) > 1
                else batches[0][key] for key in TABLE_SHAPES}
    return {key: torch.empty((0, *shape), dtype=torch.bool if key == "mask" else torch.float32)
            for key, shape in TABLE_SHAPES.items()}


def _restore_tables(raw, cache_dir, workers, batch_size):
    """Restore the tables for previously confirmed rows without re-gating them."""
    cache = _cache_path(cache_dir)
    hashes = design_hash(raw.numpy())
    truth_rows, batches = [], []
    context = get_context("spawn").Pool(workers) if workers > 1 and len(raw) else nullcontext()
    with context as pool:
        for start in range(0, len(raw), batch_size):
            stop = start + batch_size
            keys = hashes[start:stop]
            records, _ = _cache_records(raw[start:stop], keys, cache, pool)
            usable = [i for i, key in enumerate(keys) if records[key].get("flags", {}).get("finite", False)]
            if usable:
                truth_rows.extend(start + i for i in usable)
                batches.append({key: torch.stack([records[keys[i]]["tables"][key] for i in usable])
                                for key in TABLE_SHAPES})
    return {"truth_rows": torch.tensor(truth_rows, dtype=torch.int64), "truth_tables": _table_batch(batches)}


def _trusted_rows(raw, builder, reasons):
    # Check raw bounds/layout before the surrogate encodes catalogue indices.
    basic = {key: flag.cpu() for key, flag in builder.trust_region._design_flags(raw.to(builder.device)).items()}
    geometry, geometry_reasons = geometric_validity(raw.numpy())
    for i, reason in enumerate(geometry_reasons):
        if reason:
            reasons[i].append(reason)
        reasons[i].extend(key for key, flag in basic.items() if not flag[i])
    eligible = torch.nonzero(torch.from_numpy(geometry) & basic["box"] & basic["layout"]).flatten()
    if not len(eligible):
        return eligible, basic["layout"]
    trusted, flags = builder.assess_trust(raw[eligible])
    failed = {key: ~flag.cpu() for key, flag in flags.items() if key not in basic}
    for key, flag in failed.items():
        for i in eligible[flag].tolist():
            reasons[i].append(key)
    return eligible[trusted.cpu()], basic["layout"]


@torch.no_grad()
def confirm(raw, densities, *, builder=None, cache_dir=DEFAULT_CACHE, workers=1, batch_size=DEFAULT_BATCH_SIZE):
    """Return CPU results in input order. Generation and disk access are offline.

    Use accept_mask to select designs. truth_rows maps rows of truth_tables
    back to raw, including every finite generated deck. Each gate and
    density_pass has shape (designs, densities). Per-design density_margin
    bounds the widest observed passing run of samples in kg/m³.
    """
    if workers < 1 or batch_size < 1:
        raise ValueError("workers and batch_size must be positive")
    densities = density_values(densities)
    raw = torch.as_tensor(raw, dtype=torch.float32).detach().cpu()
    if raw.ndim == 1:
        raw = raw.unsqueeze(0)
    if raw.ndim != 2 or raw.shape[1] != N_RAW:
        raise ValueError(f"expected raw designs with shape (designs, {N_RAW})")
    if builder is None:
        builder = DeckBuilder(DEFAULT_CHECKPOINT, trust_region=DEFAULT_TRUST_REGION)
    if builder.trust_region is None:
        raise ValueError("truth confirmation requires a builder with a configured trust region")
    # plan-sim.md H5 applies to deck derivation as well as flight.
    torch.backends.cuda.matmul.allow_tf32 = False
    truth_builder = DeckBuilder(None, catalogue=builder.catalogue, device=builder.device)
    cache = _cache_path(cache_dir)

    hashes = design_hash(raw.numpy())
    reasons = [[] for _ in hashes]
    trusted = torch.zeros(len(raw), dtype=torch.bool)
    allowed_layout = torch.zeros_like(trusted)
    gates = {key: torch.zeros((len(raw), len(densities)), dtype=torch.bool) for key in GATES}
    envelope = {key: torch.full((len(raw), len(densities)), torch.nan) for key in ENVELOPE_FIELDS[:3]}
    envelope.update({key: torch.zeros((len(raw), len(densities)), dtype=torch.int8)
                     for key in ("up_stop", "down_stop")})
    envelope.update({key: torch.zeros_like(gates["tier1"]) for key in DIAGNOSTICS
                     if key not in envelope})
    cached = torch.zeros_like(trusted)
    generator_flags = [None] * len(raw)
    generation_seconds = torch.full((len(raw),), torch.nan, dtype=torch.float64)
    gate_seconds_per_design = torch.full_like(generation_seconds, torch.nan)
    truth_rows, truth_tables = [], []
    probe_diagnostics = {}

    context = get_context("spawn").Pool(workers) if workers > 1 and len(raw) else nullcontext()
    with context as pool:
        for start in range(0, len(raw), batch_size):
            stop = min(start + batch_size, len(raw))
            selected, layout = _trusted_rows(raw[start:stop], builder, reasons[start:stop])
            allowed_layout[start:stop] = layout
            selected = (selected + start).tolist()
            trusted[selected] = True
            records, cache_hits = _cache_records(raw[selected], [hashes[i] for i in selected], cache, pool)

            usable = []
            for i in selected:
                key = hashes[i]
                record = records[key]
                cached[i] = cache_hits[key]
                generation_seconds[i] = record["seconds"]
                if "error" in record:
                    reasons[i].append(f"generator_error: {record['error']}")
                else:
                    generator_flags[i] = record["flags"]
                    if record["flags"]["finite"]:
                        usable.append(i)
                    else:
                        reasons[i].append("nonfinite_truth_tables")
            if not usable:
                continue

            tables = {key: torch.stack([records[hashes[i]]["tables"][key] for i in usable]) for key in TABLE_SHAPES}
            started = perf_counter()
            deck = truth_builder.build_from_tables(raw[usable], tables, densities=densities,
                                                  with_controller=True, with_step_test=True)
            profile = deck.labels["by_density"]
            profile["rk4_ok"] = profile["max_abs_eigenvalue"] * DT_S <= RK4_LIMIT
            for key, flag in gates.items():
                flag[usable] = profile[key].cpu()
            for key, value in envelope.items():
                value[usable] = profile[key].cpu()
            for key, values in deck.labels["probe_diagnostics_by_density"].items():
                if key not in probe_diagnostics:
                    fill = torch.nan if values.is_floating_point() else 0
                    probe_diagnostics[key] = torch.full((len(raw), *values.shape[1:]), fill, dtype=values.dtype)
                probe_diagnostics[key][usable] = values.cpu()
            gate_seconds_per_design[usable] = (perf_counter() - started) / len(usable)
            truth_rows.extend(usable)
            truth_tables.append(tables)

    density_pass = torch.stack(tuple(gates.values())).all(0)
    accept = trusted & density_pass.all(-1)
    # Record failed gates only where a finite truth deck was evaluated.
    for key, flags in gates.items():
        for i in torch.nonzero(~flags[truth_rows].all(-1)).flatten().tolist():
            reasons[truth_rows[i]].append(key)
    return {
        "raw": raw,
        "raw_fields": list(RAW_FIELDS),
        "design_hash": hashes,
        "densities": densities,
        "accept_mask": accept,
        "trusted": trusted,
        "allowed_layout": allowed_layout,
        "gate_flags": gates,
        "diagnostics": envelope,
        "probe_diagnostics": probe_diagnostics,
        "reasons": reasons,
        "density_pass": density_pass,
        "density_margin": density_margin(densities, density_pass),
        "truth_rows": torch.tensor(truth_rows, dtype=torch.int64),
        "truth_tables": _table_batch(truth_tables),
        "checkpoint_sha256": builder.trust_region.checkpoint_sha256,
        "generator_version": schema.GENERATOR_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "generator_flags": generator_flags,
        "cache_hits": cached,
        "generation_seconds": generation_seconds,
        "gate_seconds_per_design": gate_seconds_per_design,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--densities", type=float, nargs="+", metavar="KG_M3")
    mode.add_argument("--restore-tables", action="store_true", help="Restore tables for already confirmed raw rows")
    mode.add_argument("--pack-bank", action="store_true", help="Embed restored truth tables in a confirmed bank")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trust-region", type=Path, default=DEFAULT_TRUST_REGION)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int, help="Check the first N rows of the input bank")
    args = parser.parse_args()
    if min(args.workers, args.batch_size) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers, batch-size and limit must be positive")
    if args.pack_bank and args.limit is not None:
        parser.error("--pack-bank requires the complete raw bank")
    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    if tuple(bank["raw_fields"]) != tuple(RAW_FIELDS):
        raise ValueError("bank raw field order differs from the design grammar")
    raw = bank["raw"][:args.limit]
    if "design_hash" in bank and design_hash(raw.numpy()) != list(bank["design_hash"][:args.limit]):
        raise ValueError("bank design hashes do not match the raw designs")
    if args.restore_tables or args.pack_bank:
        tables = _restore_tables(raw, args.cache_dir, args.workers, args.batch_size)
        _save(bank | tables if args.pack_bank else tables, args.out)
        return
    try:
        densities = density_values(args.densities)
    except ValueError as exc:
        parser.error(str(exc))
    builder = DeckBuilder(args.checkpoint, device=args.device, trust_region=args.trust_region)
    started = perf_counter()
    result = confirm(raw, densities, builder=builder, cache_dir=args.cache_dir,
                     workers=args.workers, batch_size=args.batch_size)
    with args.trust_region.open("rb") as stream:
        result["trust_region_sha256"] = file_digest(stream, "sha256").hexdigest()
    _save(result, args.out)
    for i, key in enumerate(result["design_hash"]):
        generation = result["generation_seconds"][i].item()
        gate = result["gate_seconds_per_design"][i].item()
        timing = f"generation={generation:.3f}s gate={gate:.3f}s/design"
        if result["cache_hits"][i]:
            timing += " (cached generation)"
        outcome = ", ".join(result["reasons"][i]) or "accepted"
        print(f"{key} {timing} density_pass={result['density_pass'][i].tolist()} {outcome}")
    print(f"{int(result['accept_mask'].sum())}/{len(raw)} accepted in {perf_counter() - started:.2f}s → {args.out}")


if __name__ == "__main__":
    main()
