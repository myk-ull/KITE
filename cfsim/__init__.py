"""cfsim — fast batched Crazyflie 2.1+ simulator (firmware legacy-setpoint stabiliser port, numba kernel)."""


def _invalidate_stale_numba_cache():
    """numba's on-disk cache (cache=True) only checks the timestamp of the file that defines a function, not of
    the modules whose constants it inlines (e.g. the state layout). Wipe the cache whenever any cfsim source
    changed so a stale kernel can never run."""
    import hashlib
    from pathlib import Path
    here = Path(__file__).resolve().parent
    h = hashlib.sha1()
    for f in sorted(here.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    stamp = here / "__pycache__" / "cfsim_src.sha1"
    digest = h.hexdigest()
    try:
        if stamp.exists() and stamp.read_text() == digest:
            return
        for f in list(here.glob("__pycache__/*.nbi")) + list(here.glob("__pycache__/*.nbc")):
            f.unlink(missing_ok=True)
        stamp.parent.mkdir(exist_ok=True)
        stamp.write_text(digest)
    except OSError:  # read-only install: numba falls back to its own checks
        pass


_invalidate_stale_numba_cache()
from .config import EXTRAS, Room, resolve_extras
from .env import CFEnv, obs_to_flu
from .params import CrazyflieParams, nominal_params, sample_params
from .state import OBS_FIELDS, STATUS_NAMES

__version__ = "0.1.0"
__all__ = ["CFEnv", "obs_to_flu", "Room", "EXTRAS", "resolve_extras", "CrazyflieParams", "nominal_params",
           "sample_params", "OBS_FIELDS", "STATUS_NAMES"]
