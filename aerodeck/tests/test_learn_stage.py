"""Exercise real O7 scanner validation through the staging entry point."""

from dataclasses import asdict
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from aerodeck import schema
from aerodeck.dataset.plan import Run, SHARD_SIZE
from aerodeck.dataset.stage import stage
from aerodeck.grammar import design_hash, layout_family, sample
from aerodeck.validate.synthetic import toy_tables


def _source(folder, run, code):
    folder.mkdir()
    metadata = asdict(run) | dict(code_hash=code, generator_version=schema.GENERATOR_VERSION,
                                  schema_version=schema.SCHEMA_VERSION, shard_size=SHARD_SIZE,
                                  commit="project stage fixture")
    (folder / "run.json").write_text(json.dumps(metadata))
    return metadata


def _shard(folder, start, raw, metadata, *, half=False):
    arrays = {key: value.numpy() for key, value in toy_tables(torch.from_numpy(raw)).items()}
    if half:
        arrays = {key: arr.astype(np.float16) if arr.dtype == np.float32 else arr
                  for key, arr in arrays.items()}
    arrays.update(raw=raw, hash=np.array(design_hash(raw)), layout=np.array(layout_family(raw)),
                  flags=np.zeros(len(raw), dtype=np.uint16), seconds=np.zeros(len(raw), dtype=np.float32),
                  phase=np.full(len(raw), "global"), error=np.full(len(raw), ""), start=start,
                  **{key: metadata[key] for key in ("code_hash", "generator_version", "commit")})
    name = f"shard_{start:09d}.npz"  # Appendix A.6.
    write = np.savez_compressed if half else np.savez
    write(folder / name, **arrays)
    return name


def test_refresh_staging_preserves_mixed_provenance_and_existing_shard(tmp_path):
    native, inbox, destination = (tmp_path / name for name in ("native", "inbox", "staged"))
    run = Run(SHARD_SIZE + 1)
    host = _source(native, run, "native-generator")
    mac = _source(inbox, run, "mac-generator")
    raw = sample(run.total, phase="global")
    inbox_name = _shard(inbox, SHARD_SIZE, raw[-1:], mac, half=True)
    # The uploader publishes by rename. A still-hidden upload is not a shard.
    (inbox / f".shard_{0:09d}.npz.upload").write_bytes(b"pending")
    opts = dict(sources=[native], inboxes=[inbox])
    with pytest.raises(ValueError, match="code hashes differ"):
        stage(destination, **opts)
    assert not destination.exists()
    opts["allow_mixed_code_hashes"] = True
    assert stage(destination, **opts) == 1
    first = destination / inbox_name
    before = first.stat().st_mtime_ns
    assert first.is_file() and not first.is_symlink()
    with np.load(first) as staged, np.load(inbox / inbox_name) as compressed:
        assert set(staged.files) == set(compressed.files)
        assert staged["static"].dtype == np.float32
        np.testing.assert_array_equal(staged["static"], compressed["static"].astype(np.float32))
        np.testing.assert_array_equal(staged["raw"], raw[-1:])
        np.testing.assert_array_equal(staged["mask"], compressed["mask"])

    native_name = _shard(native, 0, raw[:-1], host)
    assert stage(destination, **opts, require_complete=True) == run.total
    assert first.stat().st_mtime_ns == before
    assert (destination / native_name).resolve() == (native / native_name).resolve()
    manifest = json.loads((destination / "run.json").read_text())
    assert manifest["source_manifests"] == [host, mac]
    index = pq.read_table(destination / "index.parquet", columns=["index", "code_hash"])
    assert index["index"].to_pylist() == list(range(run.total))
    assert index["code_hash"].to_pylist() == [host["code_hash"]] * SHARD_SIZE + [mac["code_hash"]]


def test_stage_single_manifest_runs_regular_scanner(tmp_path):
    native, destination = tmp_path / "native", tmp_path / "staged"
    run = Run(1)
    metadata = _source(native, run, "fixture-generator")
    name = _shard(native, 0, sample(1, phase="seed"), metadata)

    assert stage(destination, sources=[native], require_complete=True) == 1
    assert (destination / name).is_symlink()
    assert json.loads((destination / "run.json").read_text()) == metadata
