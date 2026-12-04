"""Scan local or collected shards, validate provenance and write index.parquet."""

from argparse import ArgumentParser
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from aerodeck import schema
from aerodeck.grammar import N_RAW, RAW_FIELDS, design_hash, layout_family
from aerodeck.truth.sanity import BIT_FIELDS, GATE_MASK

from .generate import SHAPES
from .plan import SHARD_SIZE, Run, atomic_write, directory

BETA_ZERO = int(np.flatnonzero(schema.BETA_RAD == 0)[0])
MID_SPEED = len(schema.V_MS) // 2
# Project choice, small attached-flow neighborhood for numerical slopes.
ATTACHED = np.abs(schema.ALPHA_DEG) <= 4


def _descriptors(static, refs):
    """Direct aerodynamic descriptors at beta zero and Appendix A.2's middle speed."""
    polar = static[..., BETA_ZERO, MID_SPEED]
    alpha = schema.ALPHA_RAD[ATTACHED]
    centered = alpha - alpha.mean()
    cl = polar[:, schema.COEFFS.index("CL")]
    cd = polar[:, schema.COEFFS.index("CD")]
    cm = polar[:, schema.COEFFS.index("Cm")]
    derivative_weights = centered / (centered @ centered)
    lift_slope = cl[:, ATTACHED] @ derivative_weights
    cm_slope = cm[:, ATTACHED] @ derivative_weights
    with np.errstate(invalid="ignore", divide="ignore"):
        lift_to_drag = np.where(cd > 0, cl / cd, -np.inf).max(axis=-1)
        # Body x is forward-positive, so x_np = x_ref + c*dCm/dCL.
        x_np = refs[:, 3] + refs[:, 2] * cm_slope / lift_slope
    return {
        "max_cl_16ms": cl.max(axis=-1).astype(np.float32),
        "max_lift_to_drag_16ms": np.where(np.isfinite(lift_to_drag), lift_to_drag, np.nan).astype(np.float32),
        "x_np_body_16ms": x_np.astype(np.float32),
    }


def _mass_columns(rows, neutral_point, *, device):
    import torch

    from aerodeck.analytic.catalogue import load
    from aerodeck.analytic.mass import mass_properties

    with torch.inference_mode():
        raw = torch.as_tensor(rows, device=device)
        x_np = torch.as_tensor(neutral_point, device=device)
        mass = mass_properties(raw, x_np, load())
        return {name: mass[key].cpu().numpy() for name, key in (
            ("takeoff_mass_kg", "mass"), ("empty_mass_kg", "empty_mass"),
            ("balance_ok", "balance_ok"), ("within_mtow", "within_mtow"),
            ("mass_part_data_ok", "part_data_ok"), ("structural_ok", "structural_ok"),
        )}


def _index_table(path, run, meta, seen, device):
    start = int(path.stem.split("_")[1])
    if start % SHARD_SIZE or not 0 <= start < run.total:
        raise ValueError(f"invalid shard start: {path}")
    count = min(SHARD_SIZE, run.total - start)
    with np.load(path, allow_pickle=False) as data:
        if (start != int(data["start"].item()) or data["code_hash"].item() != meta["code_hash"]
                or data["generator_version"].item() != meta["generator_version"]):
            raise ValueError(f"shard provenance mismatch: {path}")
        rows = data["raw"]
        hashes = data["hash"].astype(str)
        layouts = data["layout"].astype(str)
        flags = data["flags"]
        seconds = data["seconds"]
        phases = data["phase"].astype(str)
        errors = data["error"].astype(str)
        if rows.shape != (count, N_RAW) or any(len(a) != count for a in (hashes, layouts, flags, seconds, phases, errors)):
            raise ValueError(f"inconsistent row count: {path}")
        for name, shape in SHAPES.items():
            array = data[name]
            expected_dtype = np.dtype(bool if name == "mask" else np.float32)
            if array.shape != (count, *shape) or array.dtype != expected_dtype:
                raise ValueError(f"unexpected {name} {array.shape}/{array.dtype}: {path}")
        if hashes.tolist() != design_hash(rows) or layouts.tolist() != layout_family(rows):
            raise ValueError(f"hash or layout mismatch: {path}")
        unique = set(hashes)
        if len(unique) != count or unique & seen:
            raise ValueError(f"duplicate design hash: {path}")
        seen.update(unique)
        if np.any(seconds < 0) or not np.isfinite(seconds).all():
            raise ValueError(f"invalid per-record timing: {path}")
        descriptors = _descriptors(data["static"], data["refs"])
        commit = data["commit"].item()
    columns = dict(
        index=np.arange(start, start + count, dtype=np.int64), hash=hashes, layout=layouts, phase=phases,
        flags=flags, sanity_pass=(flags & GATE_MASK) == 0, seconds=seconds, error=errors,
        generator_version=[meta["generator_version"]] * count, code_hash=[meta["code_hash"]] * count,
        commit=[commit] * count, shard=[path.name] * count,
    )
    columns.update({name: (flags & (1 << i)) != 0 for i, name in enumerate(BIT_FIELDS)})
    # All gate-bit columns are named explicitly as failures or warnings.
    columns["finite_failure"] = columns.pop("finite")
    for name in ("symmetry", "aileron_sign", "elevator_sign", "lift_slope", "smoothness"):
        columns[f"{name}_failure"] = columns.pop(name)
    measured = _mass_columns(rows, descriptors["x_np_body_16ms"], device=device)
    return pa.table(columns | descriptors | measured | {name: rows[:, i] for i, name in enumerate(RAW_FIELDS)})


def scan(folder, *, require_complete=False, device="cpu"):
    meta = json.loads((folder / "run.json").read_text())
    run = Run(**{key: meta[key] for key in ("total", "seed", "payload_mass", "payload_x")})
    paths = sorted(folder.glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no shards in {folder}")
    seen = set()
    count = 0
    destination = folder / "index.parquet"

    def write(handle):
        nonlocal count
        writer = None
        try:
            for path in paths:
                table = _index_table(path, run, meta, seen, device)
                if writer is None:
                    writer = pq.ParquetWriter(handle, table.schema)
                writer.write_table(table)
                count += len(table)
            if require_complete and count != run.total:
                raise ValueError(f"dataset has {count} of {run.total} designs")
        finally:
            if writer is not None:
                writer.close()

    atomic_write(destination, write, binary=True)
    print(f"{count:,}/{run.total:,} designs, {len(paths)} shards, {destination}", flush=True)
    return count


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    scan(directory(args.run), require_complete=args.require_complete, device=args.device)


if __name__ == "__main__":
    main()
