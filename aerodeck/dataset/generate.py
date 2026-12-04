"""Generate a disjoint index range of an O7 truth dataset."""

from argparse import ArgumentParser
from collections import Counter
import json
from multiprocessing import get_context
import os
import socket
from time import perf_counter

import numpy as np

from aerodeck import schema
from aerodeck.grammar import design_hash, layout_family
from aerodeck.truth.sanity import BIT_FIELDS, GATE_MASK, flag_bits

from .plan import Run, atomic_write, directory, ensure_manifest

SHAPES = dict(static=schema.STATIC_SHAPE, rates=schema.RATES_SHAPE, controls=schema.CONTROLS_SHAPE,
              mask=schema.MASK_SHAPE, refs=schema.REFS_SHAPE)
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")


def _init_worker():
    # Load NeuralFoil once per worker, ahead of a sequence of designs.
    import aerosandbox
    import neuralfoil


def _worker(job):
    from aerodeck.truth.generator import generate

    row_index, row = job
    start = perf_counter()
    try:
        result = generate(row)
    except Exception as exc:
        return row_index, None, perf_counter() - start, f"{type(exc).__name__}: {exc}"
    return row_index, result, result["seconds"], ""


def _valid_existing(path, start, stop, metadata):
    with np.load(path, allow_pickle=False) as data:
        if (len(data["raw"]) != stop - start or int(data["start"].item()) != start
                or data["code_hash"].item() != metadata["code_hash"]
                or data["generator_version"].item() != metadata["generator_version"]):
            raise ValueError(f"existing shard conflicts with the run manifest: {path}")


def _generate_shard(folder, run, metadata, start, stop, pool):
    path = folder / f"shard_{start:09d}.npz"
    if path.exists():
        _valid_existing(path, start, stop, metadata)
        print(f"skip {path.name}", flush=True)
        return None
    rows, phases = run.sampling_rows(start, stop)
    count = len(rows)
    arrays = {
        key: np.zeros((count, *shape), dtype=bool if key == "mask" else np.float32)
        for key, shape in SHAPES.items()
    }
    arrays.update(
        raw=rows, hash=np.asarray(design_hash(rows), dtype="U16"), phase=phases,
        layout=np.asarray(layout_family(rows), dtype="U16"), flags=np.zeros(count, dtype=np.uint16),
        seconds=np.zeros(count, dtype=np.float32), error=np.full(count, "", dtype="U240"),
        start=np.asarray(start, dtype=np.int64), code_hash=np.asarray(metadata["code_hash"]),
        generator_version=np.asarray(metadata["generator_version"]), commit=np.asarray(metadata["commit"]),
    )
    results = map(_worker, enumerate(rows)) if pool is None else pool.imap_unordered(_worker, enumerate(rows), chunksize=1)
    errors = Counter()
    for i, deck, seconds, error in results:
        arrays["seconds"][i] = seconds
        if deck is None:
            # Preserve the failed input and mark unavailable tables as NaN.
            for key in ("static", "rates", "controls", "refs"):
                arrays[key][i] = np.nan
            arrays["flags"][i] = (1 << BIT_FIELDS.index("generator_error")) | (1 << BIT_FIELDS.index("finite"))
            arrays["error"][i] = error
            errors[error] += 1
        else:
            for key in SHAPES:
                arrays[key][i] = deck[key]
            arrays["flags"][i] = flag_bits(deck["flags"])
    atomic_write(path, lambda handle: np.savez(handle, **arrays), binary=True)
    flags = arrays["flags"]
    passed = np.count_nonzero((flags & GATE_MASK) == 0)
    print(f"{path.name} [{start}, {stop}) {passed}/{count} sanity-pass; "
          f"mean user time {arrays['seconds'].mean():.3f} s", flush=True)
    for error, n in errors.most_common():
        print(f"  {n} × {error}", flush=True)
    return count


def generate_range(folder, run, *, start=0, stop=None, workers=1):
    ranges = run.ranges(start, stop)
    if workers < 1:
        raise ValueError("workers must be positive")
    metadata = ensure_manifest(folder, run)
    for variable in THREAD_LIMITS:
        os.environ[variable] = "1"

    begin = perf_counter()
    new_count = 0
    ready = [(a, b) for a, b in ranges if not (folder / f"shard_{a:09d}.npz").exists()]
    for a, b in set(ranges) - set(ready):
        _valid_existing(folder / f"shard_{a:09d}.npz", a, b, metadata)
    if not ready:
        print(f"All {len(ranges)} requested shards already exist.", flush=True)
        return 0
    if workers == 1:
        _init_worker()
        for a, b in ready:
            new_count += _generate_shard(folder, run, metadata, a, b, None) or 0
    else:
        with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            for a, b in ready:
                new_count += _generate_shard(folder, run, metadata, a, b, pool) or 0
    elapsed = perf_counter() - begin
    timing = dict(host=socket.gethostname(), workers=workers, new_count=new_count, wall_seconds=elapsed,
                  per_second=new_count / elapsed, start=ranges[0][0], stop=ranges[-1][1])
    if new_count:
        path = folder / f"timing_{ranges[0][0]:09d}_{ranges[-1][1]:09d}.json"
        atomic_write(path, lambda handle: json.dump(timing, handle, indent=2))
    print(f"{new_count} designs in {elapsed:.2f} s on {workers} workers ({new_count / elapsed:.2f}/s).", flush=True)
    return new_count


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--payload-mass", type=float, default=0.)
    parser.add_argument("--payload-x", type=float, default=0.)
    args = parser.parse_args()
    generate_range(directory(args.run), Run(args.total, args.seed, args.payload_mass, args.payload_x),
                   start=args.start, stop=args.stop, workers=args.workers)


if __name__ == "__main__":
    main()
