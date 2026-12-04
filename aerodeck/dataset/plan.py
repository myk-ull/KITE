"""Index-stable seed, local and Sobol sampling plan."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

from aerodeck import schema
from aerodeck.grammar import N_RAW, sample
from aerodeck.grammar.sampling import seed_bank

SHARD_SIZE = 256  # §15 O7.
LOCAL_SHARE = .30  # §12.1.
PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parent
PHASES = ("seed", "local", "global")
DATA = REPO / "data"


@dataclass(frozen=True)
class Run:
    total: int
    seed: int = 0
    payload_mass: float = 0.
    payload_x: float = 0.

    def __post_init__(self):
        if self.total < 1 or self.seed < 0:
            raise ValueError("total must be positive and seed nonnegative")
        if min(self.payload_mass, self.payload_x) < 0 or not np.isfinite([self.payload_mass, self.payload_x]).all():
            raise ValueError("mission requires a finite nonnegative mass and bay location")

    def ranges(self, start=0, stop=None):
        stop = self.total if stop is None else stop
        if not 0 <= start < stop <= self.total or start % SHARD_SIZE or (stop != self.total and stop % SHARD_SIZE):
            raise ValueError(f"ranges must be inside the run and aligned to {SHARD_SIZE}, except the final shard")
        return [(i, min(i + SHARD_SIZE, stop)) for i in range(start, stop, SHARD_SIZE)]

    def sampling_rows(self, start, stop):
        seeds = min(self.total, len(seed_bank()))
        local = round(LOCAL_SHARE * (self.total - seeds))
        rows = np.empty((stop - start, N_RAW), dtype=np.float32)
        phases = np.empty(stop - start, dtype="U6")
        boundaries = (0, seeds, seeds + local, self.total)
        for phase, begin, end in zip(PHASES, boundaries, boundaries[1:]):
            left, right = max(begin, start), min(end, stop)
            if left < right:
                selection = slice(left - start, right - start)
                rows[selection] = sample(
                    right - left, self.seed, phase, start=left - begin,
                    payload_mass=self.payload_mass, payload_x=self.payload_x,
                )
                phases[selection] = phase
        return rows, phases


def code_hash():
    """Fingerprint the working tree actually used for geometry and decks."""
    inputs = [
        PACKAGE / "schema.py", Path(__file__), Path(__file__).with_name("generate.py"),
        *sorted((PACKAGE / "grammar").glob("*.py")), *sorted((PACKAGE / "truth").glob("*.py")),
        *sorted((PACKAGE / "analytic").glob("*.json")),
    ]
    digest = sha256()
    for path in inputs:
        digest.update(path.relative_to(PACKAGE).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def commit_hash():
    given = os.environ.get("AERODECK_GIT_COMMIT")
    if given:
        return given
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=False)
    return result.stdout.strip() or "unavailable"


def directory(name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("run must be one directory name")
    return DATA / name


def atomic_write(path, write, *, binary=False):
    """Write to the target filesystem, then publish the complete file by rename."""
    with NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent, prefix=f".{path.name}.",
                            suffix=".tmp", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def metadata(run):
    return asdict(run) | {
        "generator_version": schema.GENERATOR_VERSION, "schema_version": schema.SCHEMA_VERSION,
        "code_hash": code_hash(), "commit": commit_hash(), "shard_size": SHARD_SIZE,
    }


def ensure_manifest(folder, run):
    """Create or validate the run contract before touching any shards."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "run.json"
    new = metadata(run)
    if not path.exists():
        atomic_write(path, lambda handle: json.dump(new, handle, indent=2))
    old = json.loads(path.read_text())
    comparable = {k: v for k, v in new.items() if k != "commit"}
    if any(old.get(key) != value for key, value in comparable.items()):
        raise ValueError(f"existing run parameters or source hash differ in {path}; use a new run name")
    return old
