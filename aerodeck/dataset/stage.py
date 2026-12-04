"""Refresh an O7 training run from completed native and Mac inbox shards."""

from argparse import ArgumentParser
from dataclasses import fields
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq

from aerodeck import schema
from .plan import Run, SHARD_SIZE, atomic_write, directory
from .scan import _index_table, scan

SHARD_NAME = re.compile(r"shard_[0-9]{9}\.npz")  # Appendix A.6 naming.


def _convert(source, destination):
    # The Mac uploader quantizes float32 arrays of rank >= 2 except raw.
    # Promote only its half-precision arrays. Preserve all metadata and masks.
    with np.load(source, allow_pickle=False) as archive:
        arrays = {}
        for key in archive.files:
            value = archive[key]
            arrays[key] = (value.astype(np.float32)
                           if value.dtype == np.float16 and value.ndim >= 2 and key != "raw"
                           else value)
    atomic_write(destination, lambda handle: np.savez(handle, **arrays), binary=True)


def _scan_mixed(folder, files, run, *, require_complete, device):
    # The ordinary scanner accepts one code hash per run. Reuse its full shard
    # validation and keep each source hash in the shared Parquet index.
    seen = set()
    count = 0

    def write(handle):
        nonlocal count
        writer = None
        try:
            for name, (_, _, metadata) in sorted(files.items()):
                table = _index_table(folder / name, run, metadata, seen, device)
                if writer is None:
                    writer = pq.ParquetWriter(handle, table.schema)
                writer.write_table(table)
                count += len(table)
            if require_complete and count != run.total:
                raise ValueError(f"dataset has {count} of {run.total} designs")
        finally:
            if writer is not None:
                writer.close()

    destination = folder / "index.parquet"
    atomic_write(destination, write, binary=True)
    print(f"{count:,}/{run.total:,} designs, {len(files)} shards, {destination}", flush=True)
    return count


def stage(folder, *, sources=(), inboxes=(), allow_mixed_code_hashes=False,
          require_complete=False, device="cpu"):
    folder = Path(folder).resolve()
    manifests = []
    files = {}
    for paths, convert in ((sources, False), (inboxes, True)):
        for path in paths:
            source = Path(path).resolve(strict=True)
            if source == folder:
                raise ValueError(f"source is the staging destination: {source}")
            metadata = json.loads((source / "run.json").read_text())
            manifests.append(metadata)
            for shard in source.glob("shard_*.npz"):
                if not SHARD_NAME.fullmatch(shard.name):
                    continue  # Ignore names outside the published shard contract.
                entry = (shard.resolve(strict=True), convert, metadata)
                if files.setdefault(shard.name, entry) != entry:
                    raise ValueError(f"overlapping sources for {shard.name}")
    if not files:
        raise FileNotFoundError("no published shards in staging sources")

    base = manifests[0]
    shared = {key: value for key, value in base.items() if key not in ("code_hash", "commit")}
    if any({key: value for key, value in meta.items() if key not in ("code_hash", "commit")} != shared
           for meta in manifests):
        raise ValueError("source manifests disagree on run parameters or schema")
    run = Run(**{field.name: base[field.name] for field in fields(Run)})
    if base["shard_size"] != SHARD_SIZE:
        raise ValueError("source shard size disagrees with the scanner")
    if base["schema_version"] != schema.SCHEMA_VERSION:
        raise ValueError("source schema version disagrees with the scanner")
    mixed = len({meta["code_hash"] for meta in manifests}) > 1
    if mixed and not allow_mixed_code_hashes:
        raise ValueError("source code hashes differ; use --allow-mixed-code-hashes after reviewing provenance")
    manifest = base if not mixed else shared | {
        "source_manifests": [dict(meta) for meta in manifests]
    }

    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "run.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"existing staging manifest differs: {manifest_path}")
    stale = set(path.name for path in folder.glob("shard_*.npz")) - files.keys()
    if stale:
        raise ValueError(f"staged shards no longer have a supplied source: {sorted(stale)}")

    linked = converted = 0
    for name, (source, convert, _) in sorted(files.items()):
        destination = folder / name
        if destination.is_symlink():
            if convert or destination.resolve() != source:
                raise ValueError(f"existing symlink conflicts with its source: {destination}")
        elif destination.exists():
            if not convert or not destination.is_file():
                raise ValueError(f"existing file conflicts with its source: {destination}")
        elif convert:
            _convert(source, destination)
            converted += 1
        else:
            destination.symlink_to(source)
            linked += 1
    if not manifest_path.exists():
        atomic_write(manifest_path, lambda handle: json.dump(manifest, handle, indent=2))
    print(f"staged {linked} new links and {converted} new conversions; indexing {len(files)} shards", flush=True)
    if mixed:
        return _scan_mixed(folder, files, run, require_complete=require_complete, device=device)
    return scan(folder, require_complete=require_complete, device=device)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="destination name under data/")
    parser.add_argument("--source", action="append", type=Path, default=[], help="native float32 run; repeatable")
    parser.add_argument("--inbox", action="append", type=Path, default=[], help="Mac float16 inbox; repeatable")
    parser.add_argument("--allow-mixed-code-hashes", action="store_true", help="retain multiple generator provenances")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--device", default="cpu", help="device for the scanner's mass descriptors")
    opts = parser.parse_args()
    stage(directory(opts.run), sources=opts.source, inboxes=opts.inbox,
          allow_mixed_code_hashes=opts.allow_mixed_code_hashes, require_complete=opts.require_complete,
          device=opts.device)


if __name__ == "__main__":
    main()
