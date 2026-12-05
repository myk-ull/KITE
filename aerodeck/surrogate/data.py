"""Load O7 shards and assign stable, mutually exclusive held-out sets."""

from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from aerodeck import schema
from .model import BETA_ZERO, DRAG, STATIC_HALF, TABLES, control_structure

FIELDS = ("raw", *TABLES, "mask", "refs")
TESTS = ("test_random", "test_canard", "test_corner")
SPLITS = ("train", "val", *TESTS)
# Project choice: modest working chunk to limit temporary RAM while reducing.
SCALE_CHUNK = 512


@dataclass
class Dataset:
    data: dict
    hashes: np.ndarray
    layouts: np.ndarray
    features: torch.Tensor
    split: dict
    skipped: int = 0
    split_policy: str = "ood-holdouts"

    def to_batch(self, indices, device):
        # NumPy gathers large CPU-resident rows without starting a torch kernel.
        return {key: torch.from_numpy(self.data[key][indices]).to(device)
                for key in (*TABLES, "mask", "refs")}


def corner_mask(raw):
    from aerodeck.grammar import DESIGN_SPEC, FIELD_INDEX

    # Project choice: evaluate a high-aspect-ratio corner using the high-span
    # quartile and the low-chord half of the declared geometry box.
    span_i, chord_i = (FIELD_INDEX[k] for k in ("wing_span", "wing_root_chord"))
    span = DESIGN_SPEC[span_i].bounds
    chord = DESIGN_SPEC[chord_i].bounds
    return ((raw[:, span_i] >= span[0] + 0.75 * (span[1] - span[0]))
            & (raw[:, chord_i] <= (chord[0] + chord[1]) / 2))


def make_splits(hashes, layouts, corner, forced_train=None, *, split_policy="ood-holdouts"):
    # Project choice: stable 80/10/10 random assignment after the two OOD holdouts.
    buckets = np.fromiter(
        (int.from_bytes(blake2b(h.encode(), digest_size=8, person=b"aero-split-v1").digest(), "little") % 10
         for h in hashes), dtype=np.int64, count=len(hashes)
    )
    canard = np.char.lower(layouts.astype(str)) == "canard"
    corner = corner & ~canard
    if split_policy == "all-layouts":
        # Section 8.4 deployment: keep the old hash buckets for existing
        # random holdouts, and apply them to the former OOD holdouts too.
        canard = np.zeros_like(canard)
        corner = np.zeros_like(corner)
    elif split_policy != "ood-holdouts":
        raise ValueError(f"unknown split policy {split_policy!r}")
    eligible = ~(canard | corner)
    forced = np.zeros(len(hashes), dtype=bool) if forced_train is None else forced_train
    split = dict(train=eligible & ((buckets >= 2) | forced),
                 val=eligible & (buckets == 1) & ~forced,
                 test_random=eligible & (buckets == 0) & ~forced,
                 test_canard=canard, test_corner=corner)
    return {key: np.flatnonzero(value) for key, value in split.items()}



def verify_holdouts(dataset, expected):
    if expected is None:
        raise ValueError("checkpoint has no frozen held-out hash metadata")
    for split in TESTS:
        hashes = set(dataset.hashes[dataset.split[split]])
        if hashes != set(expected[split]):
            raise ValueError(f"{split} differs from the checkpoint's frozen held-out hashes")


def _shard_rows(path):
    # Appendix A.6 shards may be compressed. Read just the NPY hash member for
    # sizing, so allocation is one copy of the whole corpus rather than two.
    with ZipFile(path) as archive, archive.open("hash.npy") as member:
        return len(np.load(member, allow_pickle=False))


def load_data(directories, *, feature_encoder=None, corner_selector=None, extra_train=(),
              split_policy="ood-holdouts"):
    import pyarrow.parquet as pq

    if feature_encoder is None:
        from aerodeck.grammar import aero_features
        feature_encoder = aero_features
    if corner_selector is None:
        corner_selector = corner_mask
    directories = tuple(Path(path) for path in directories)
    extra_train = tuple(Path(path) for path in extra_train)
    plans = []
    labels = {}
    for folder in (*directories, *extra_train):
        shards = sorted(folder.glob("shard_*.npz"))
        if not shards:
            raise FileNotFoundError(f"no O7 shards at {folder}")
        index = pq.read_table(folder / "index.parquet", columns=["hash", "layout"]).to_pydict()
        labels.update({str(h): str(layout) for h, layout in zip(index["hash"], index["layout"])})
        plans.extend((path, folder in extra_train, _shard_rows(path)) for path in shards)

    capacity = sum(plan[2] for plan in plans)
    arrays = {}
    hashes = np.empty(capacity, dtype="U16")
    forced = np.empty(capacity, dtype=bool)
    cursor = 0
    seen = set()
    skipped = 0
    shapes = dict(static=schema.STATIC_SHAPE, rates=schema.RATES_SHAPE,
                  controls=schema.CONTROLS_SHAPE, mask=schema.MASK_SHAPE, refs=schema.REFS_SHAPE)
    for path, additional, expected in plans:
        with np.load(path, allow_pickle=False) as shard:
            h = shard["hash"].astype(str)
            rows = {key: shard[key] for key in FIELDS}
        if len(h) != expected or any(len(row) != expected for row in rows.values()):
            raise ValueError(f"inconsistent row count in {path}")
        if any(rows[key].shape[1:] != shape for key, shape in shapes.items()):
            raise ValueError(f"deck shape disagrees with schema in {path}")
        finite = np.ones(expected, dtype=bool)
        for key in ("raw", *TABLES, "refs"):
            finite &= np.isfinite(rows[key]).reshape(expected, -1).all(axis=1)
        use = []
        for i, value in enumerate(h):
            if not finite[i] or value in seen:
                skipped += 1
                continue
            if value not in labels:
                raise ValueError(f"{value} from {path} missing from the Parquet index")
            if len(value) != 16:
                raise ValueError(f"expected a 16-character design hash in {path}")
            seen.add(value)
            use.append(i)
        if not use:
            continue
        if not arrays:
            arrays = {key: np.empty((capacity, *value.shape[1:]), dtype=bool if key == "mask" else np.float32)
                      for key, value in rows.items()}
        sl = slice(cursor, cursor + len(use))
        hashes[sl], forced[sl] = h[use], additional
        for key, value in rows.items():
            arrays[key][sl] = value[use]
        cursor += len(use)
    if cursor == 0:
        raise ValueError("no finite designs in dataset")
    arrays = {key: value[:cursor] for key, value in arrays.items()}
    hashes = hashes[:cursor]
    layouts = np.array([labels[h] for h in hashes])
    features = feature_encoder(torch.from_numpy(arrays["raw"]))
    splits = make_splits(hashes, layouts, corner_selector(arrays["raw"]), forced[:cursor],
                         split_policy=split_policy)
    return Dataset(arrays, hashes, layouts, features, splits, skipped, split_policy)


def estimate_scales(dataset):
    """Per-channel training RMS. Ignore absent and structurally zero controls."""
    sums, counts = {}, {}
    allowed = control_structure().numpy()
    for indices in np.array_split(dataset.split["train"], max(
            1, (len(dataset.split["train"]) + SCALE_CHUNK - 1) // SCALE_CHUNK)):
        mask = dataset.data["mask"][indices]
        for key in (*TABLES, "refs"):
            values = dataset.data[key][indices]
            axes = tuple(range(3 if key == "controls" else 2, values.ndim))
            squared = np.square(values).sum(axis=axes, dtype=np.float64)
            n_points = int(np.prod(values.shape[-len(axes):])) if axes else 1
            if key == "controls":
                valid = mask[:, :, None] & allowed[None]
                total = (squared * valid).sum(axis=0)
                count = valid.sum(axis=0) * n_points
            else:
                total = squared.sum(axis=0)
                count = np.full_like(total, len(values) * n_points)
            sums[key] = sums.get(key, 0) + total
            counts[key] = counts.get(key, 0) + count
    scales = {}
    for key in sums:
        mean = np.divide(sums[key], counts[key], out=np.ones_like(sums[key]), where=counts[key] > 0)
        # Project choice: constant-zero channels use unit scale.
        scales[key] = torch.from_numpy(np.sqrt(np.where(mean > 0, mean, 1)).astype(np.float32))
    return scales


def estimate_drag_reference(dataset):
    """Geometric mean positive CD at the grid knots used by the even head."""
    # Project choice: process the same bounded chunks as the RMS estimates.
    # Nonpositive finite values have no logarithm and remain in the table loss.
    indices = dataset.split["train"]
    total = np.zeros(STATIC_HALF[1:], dtype=np.float64)
    count = np.zeros_like(total)
    for start in range(0, len(indices), SCALE_CHUNK):
        cd = dataset.data["static"][indices[start:start + SCALE_CHUNK], DRAG, :, BETA_ZERO:]
        positive = cd > 0
        total += np.log(cd, out=np.zeros_like(cd), where=positive).sum(axis=0, dtype=np.float64)
        count += positive.sum(axis=0)
    # Use the corpus-wide geometric mean at any knot without a positive label.
    # Unit reference is the neutral fallback if the whole training set lacks CD.
    fallback = total.sum() / count.sum() if count.any() else 0
    log_reference = np.divide(total, count, out=np.full_like(total, fallback), where=count > 0)
    return torch.from_numpy(np.exp(log_reference).astype(np.float32))
