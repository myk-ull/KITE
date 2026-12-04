"""Regenerate truth for the leaders of a surrogate profile ranking."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shlex
import sys

import numpy as np
import pyarrow.parquet as pq

from aerodeck.dataset.plan import atomic_write
from aerodeck.grammar import N_RAW, RAW_FIELDS, design_hash, layout_family, sample

MODULE = "aerodeck.validate.verify_top"
RANK_METRICS = {"endurance_s": "endurance", "max_ld": "maximum L/D"}
# User-requested cohort size and rank comparison depth.
TOP_COUNT = 100
DISPLAY_COUNT = 20
LOCATORS = ("hash", "layout", "input_origin", "index", "fresh_sample_index")


def select_rankings(path, count):
    """Rank finite profiles with an explicit Tier 1 pass, breaking ties by hash."""
    if count < 1:
        raise ValueError("cohort size must be positive")
    table = pq.read_table(path, columns=[*LOCATORS, "surrogate.tier1",
                                        *(f"surrogate.{key}" for key in RANK_METRICS)])
    rows = table.to_pylist()
    hashes = {row["hash"] for row in rows}
    if len(hashes) != len(rows) or None in hashes:
        raise ValueError("source profiles must have unique, non-null design hashes")
    eligible = [row for row in rows if row["tier1"] is True]
    rankings = {}
    for metric in RANK_METRICS:
        candidates = [row for row in eligible if finite(row[metric])]
        rankings[metric] = sorted(candidates, key=lambda row: (-row[metric], row["hash"]))[:count]
    return rankings, len(table), len(eligible)


def finite(value):
    return value is not None and np.isfinite(value)


def union(rankings):
    return {row["hash"]: row for cohort in rankings.values() for row in cohort}


def restore_raw(selected, index, metadata):
    """Recover exact original float32 rows from O7 or a Sobol sample index."""
    keys = sorted(selected)
    raw = np.empty((len(keys), N_RAW), dtype=np.float32)
    indexed = [h for h in keys if selected[h]["input_origin"] == "o7_index"]
    originals = {}
    if indexed:
        if index is None:
            raise ValueError("selected O7 profiles require their original index")
        rows = pq.read_table(index, columns=["hash", "index", *RAW_FIELDS],
                             filters=[("hash", "in", indexed)])
        originals = {row["hash"]: row for row in rows.to_pylist()}
        if len(rows) != len(originals) or set(originals) != set(indexed):
            raise ValueError("each selected O7 hash must occur exactly once in the original index")

    fresh = [h for h in keys if selected[h]["input_origin"] == "fresh_global"]
    if fresh:
        try:
            mission = dict(seed=int(metadata[b"fresh_seed"]),
                           payload_mass=float(metadata[b"fresh_payload_mass_kg"]),
                           payload_x=float(metadata[b"fresh_payload_x_m"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("fresh profiles require Sobol seed and payload metadata") from exc

    for i, h in enumerate(keys):
        row = selected[h]
        origin = row["input_origin"]
        if origin == "o7_index":
            if row["index"] is None or row["index"] != originals[h]["index"]:
                raise ValueError(f"original O7 index disagrees for {h}")
            raw[i] = [originals[h][field] for field in RAW_FIELDS]
        elif origin == "fresh_global":
            start = row["fresh_sample_index"]
            if start is None or start < 0:
                raise ValueError(f"invalid fresh sample index for {h}")
            raw[i] = sample(1, phase="global", start=start, **mission)[0]
        else:
            raise ValueError(f"unknown input origin {origin!r} for {h}")

    layouts = layout_family(raw)
    for h, rebuilt, layout in zip(keys, design_hash(raw), layouts, strict=True):
        if h != rebuilt or selected[h]["layout"] != layout:
            raise ValueError(f"reconstructed design hash or layout disagrees for {h}: {rebuilt}, {layout}")
    return dict(raw=raw, hash=np.asarray(keys), layout=np.asarray(layouts))


def prepare(path, index, queue, *, count):
    rankings, total, eligible = select_rankings(path, count)
    selected = union(rankings)
    if not selected:
        raise ValueError("no eligible, finite Tier 1 designs in the input profiles")
    metadata = pq.read_schema(path).metadata or {}
    if index is None and metadata.get(b"o7_index"):
        index = Path(metadata[b"o7_index"].decode())
    arrays = restore_raw(selected, index, metadata)
    queue.parent.mkdir(parents=True, exist_ok=True)
    if queue.exists():
        with np.load(queue, allow_pickle=False) as existing:
            if not all(np.array_equal(existing[key], value) for key, value in arrays.items()):
                raise ValueError(f"existing queue differs from the requested cohort: {queue}")
    else:
        atomic_write(queue, lambda handle: np.savez(handle, **arrays), binary=True)
    print(f"{total:,} input profiles, {eligible:,} Tier 1 passes, "
          f"{len(selected)} unique selected rows ({len(rankings['endurance_s'])} endurance, "
          f"{len(rankings['max_ld'])} max L/D): {queue}", flush=True)


def profile_both(data, checkpoint, output, *, device, batch_size, base_commit):
    """Run the existing paired profiler with externally supplied provenance."""
    from unittest.mock import patch

    from aerodeck.validate import profiles

    parquet = Path(f"{output}.parquet")
    if parquet.exists():
        metadata = pq.read_schema(parquet).metadata or {}
        indexed = metadata.get(b"o7_index", b"").decode()
        if (metadata.get(b"profile_sources") != b"surrogate,truth" or not indexed
                or Path(indexed).resolve() != (data / "index.parquet").resolve()):
            raise ValueError(f"output would replace profiles from another selection: {parquet}")
    argv = ["--source", "both", "--data", str(data), "--checkpoint", str(checkpoint),
            "--device", device, "--batch-size", str(batch_size), "--out", str(output)]
    command = shlex.join((sys.executable, "-m", profiles.MODULE, *argv))
    profiler_sha = sha256(Path(profiles.__file__).read_bytes()).hexdigest()

    # The existing header resolves HEAD by invoking git. Only substitute the
    # header so generation, labels, export, and all other diagnostics run as-is.
    def header(title, _module):
        return [f"# {title}", "", f"Base commit `{base_commit}`", "",
                f"Profiler module SHA-256 `{profiler_sha}`", "", f"`{command}`", ""]

    with patch.object(profiles, "report_header", header):
        profiles.main(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare", help="reconstruct selected designs for active.generate")
    prepare_args.add_argument("--profiles", type=Path, required=True)
    prepare_args.add_argument("--index", type=Path, help="override the original O7 index path in profile metadata")
    prepare_args.add_argument("--queue", type=Path, required=True)
    prepare_args.add_argument("--count", type=int, default=TOP_COUNT)
    profile_args = commands.add_parser("profile", help="run the existing profiler with --source both")
    profile_args.add_argument("--data", type=Path, required=True)
    profile_args.add_argument("--checkpoint", type=Path, required=True)
    profile_args.add_argument("--out", type=Path, required=True)
    profile_args.add_argument("--device", default="cpu")
    # Project choice: match the source ranking's runtime batch size.
    profile_args.add_argument("--batch-size", type=int, default=2048)
    profile_args.add_argument("--base-commit", required=True)
    report_args = commands.add_parser("report", help="compare selected designs against their regenerated truth")
    report_args.add_argument("--profiles", type=Path, required=True)
    report_args.add_argument("--paired", type=Path, required=True)
    report_args.add_argument("--data", type=Path, required=True)
    report_args.add_argument("--checkpoint", type=Path, required=True)
    report_args.add_argument("--out", type=Path, required=True)
    report_args.add_argument("--device", default="cpu")
    report_args.add_argument("--count", type=int, default=TOP_COUNT)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.profiles, args.index, args.queue, count=args.count)
    elif args.command == "profile":
        profile_both(args.data, args.checkpoint, args.out, device=args.device,
                     batch_size=args.batch_size, base_commit=args.base_commit)
    else:
        from .verify_top_report import write

        write(source=args.profiles, paired=args.paired, data=args.data, checkpoint=args.checkpoint,
              output=args.out, count=args.count, device=args.device, argv=argv)


if __name__ == "__main__":
    main()
