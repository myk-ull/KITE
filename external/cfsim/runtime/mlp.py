"""NumPy-only inference of the fly-to-marker MLP (no torch). Export format: ``.npz`` written by train/bc.py.

    pol = MLPPolicy.load("models/fly/student.npz")
    pol.reset()                                 # or reset(mask) at episode starts
    action = pol.act(log, target)               # (N, 13) cflib log, (N, 3) takeoff-frame target -> (N, 4)

npz keys: ``W0 b0 W1 b1 ... W{L} b{L}`` (float32, W (in, out)), ``obs_mean obs_std`` (OBS_DIM), ``act_scale
act_offset`` (4), ``out_margin`` (scalar), ``activation`` ("tanh" | "relu"), ``obs_spec_version``, ``obs_dim``,
``features`` (names), ``meta`` (JSON string: training info), ``metadata_json`` (JSON string, the deploy contract of
plan-fixes.md "Shared interface": obs_version "v1"|"v2", firmware, cmd_hz, drones_on_dongle,
train_sample_age_ms {p50, p95}, trained, git_free_hash = ``weights_hash``, expert_gains; files from before 2026-12-04
have none -> ``metadata == {}``).
Obs spec v2 (``obs_spec_version`` 2): the policy runs a shadow ``PositionExpert`` (gains from metadata
``expert_gains``) on the same log/targets to compute the integrator features (runtime/obs.py); ``reset`` resets it.
Obs spec v3 (``obs_spec_version`` 3, MLP #2 "track", plan-track.md): metadata ``task: "track"``, ``obs_version: 3``,
``max_target_speed``, ``warm_start_from``; the shadow controller is a ``TrackingExpert`` (the v3 teacher), and
``act(log, target)`` takes target (N, 3) (marker velocity 0) or (N, 6) ``[x, y, z, vx, vy, vz]``. v1/v2 policies
accept (N, 6) too and ignore columns 3:6. A v3 policy scales a marker velocity above metadata ``max_target_speed``
(0.5 m/s) down to it before use (amendment A2 in plan-track.md: unclamped, MLP #2 extrapolates badly at 1-2 m/s). ``warm_start_v3`` builds a v3 parameter set from a v2 one (MLP #1) that
outputs exactly what the v2 model outputs, whatever the marker velocity (3 zero rows appended to W0).
Forward: xn = (x - mean)/std; hidden layers act(xn W + b); a = clip((1 + out_margin) tanh(z), -1, 1);
action = a * act_scale + act_offset. ``act`` keeps the last action itself (the previous-action features).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .obs import OBS_VERSIONS, PREV_ACTION_RESET, build_obs, obs_dim

_ACT = {"tanh": np.tanh, "relu": lambda h: np.maximum(h, 0.0)}


def weights_hash(params: dict) -> str:
    """sha256 (hex) of W0, b0, W1, b1, ..., obs_mean, obs_std as float32 bytes in that order ("git_free_hash")."""
    h = hashlib.sha256()
    nl = sum(1 for k in params if k.startswith("W") and k[1:].isdigit())
    for i in range(nl):
        for k in (f"W{i}", f"b{i}"):
            h.update(np.ascontiguousarray(np.asarray(params[k], np.float32)).tobytes())
    for k in ("obs_mean", "obs_std"):
        h.update(np.ascontiguousarray(np.asarray(params[k], np.float32)).tobytes())
    return h.hexdigest()


class MLPPolicy:
    def __init__(self, params: dict, n: int | None = None):
        p = {k: params[k] for k in params}
        ver = int(np.asarray(p["obs_spec_version"]))
        if ver not in OBS_VERSIONS:
            raise ValueError(f"model obs spec v{ver} not supported by this runtime (known {sorted(OBS_VERSIONS)})")
        if int(np.asarray(p["obs_dim"])) != obs_dim(ver):
            raise ValueError(f"model obs_dim does not match runtime.obs obs_dim({ver})")
        self.obs_version = ver
        nl = sum(1 for k in p if k.startswith("W") and k[1:].isdigit())
        self.W = [np.asarray(p[f"W{i}"], np.float32) for i in range(nl)]
        self.b = [np.asarray(p[f"b{i}"], np.float32) for i in range(nl)]
        self.obs_mean = np.asarray(p["obs_mean"], np.float32)
        self.obs_std = np.asarray(p["obs_std"], np.float32)
        self.act_scale = np.asarray(p["act_scale"], np.float64)
        self.act_offset = np.asarray(p["act_offset"], np.float64)
        self.out_margin = float(np.asarray(p["out_margin"]))
        self.activation = str(np.asarray(p["activation"]))
        self._act = _ACT[self.activation]
        meta = p.get("meta")
        self.meta = json.loads(str(np.asarray(meta))) if meta is not None else {}
        md = p.get("metadata_json")
        self.metadata = json.loads(str(np.asarray(md))) if md is not None else {}
        self.weights_hash = weights_hash(p)
        if self.metadata.get("git_free_hash") not in (None, self.weights_hash):
            raise ValueError("metadata git_free_hash does not match the weights (file modified or corrupt)")
        self.expert_gains = self.metadata.get("expert_gains")
        if ver >= 2 and self.expert_gains is None:
            raise ValueError(f"obs spec v{ver} model without metadata expert_gains")
        self.task = self.metadata.get("task", "track" if ver == 3 else "fly_to")
        mts = self.metadata.get("max_target_speed")
        self.max_target_speed = float(mts) if (ver == 3 and mts is not None) else None
        self.shadow = None
        self.path = None
        self.n = None
        self.last_action = None
        if n is not None:
            self._alloc(n)

    @classmethod
    def load(cls, path, n: int | None = None) -> "MLPPolicy":
        with np.load(path, allow_pickle=False) as z:
            pol = cls({k: z[k] for k in z.files}, n)
        pol.path = str(path)
        return pol

    def _alloc(self, n):
        self.n = int(n)
        self.last_action = np.tile(PREV_ACTION_RESET, (self.n, 1)).astype(np.float64)
        if self.obs_version >= 2:
            from .expert import PositionExpert, TrackingExpert
            g = dict(self.expert_gains)
            cls = TrackingExpert if self.obs_version == 3 else PositionExpert
            self.shadow = cls(self.n, hz=float(self.metadata.get("cmd_hz", 100)),
                              firmware=self.metadata.get("firmware", "2026.08"),
                              **{k: (tuple(v) if isinstance(v, list) else v) for k, v in g.items()})

    def reset(self, mask=None):
        if self.n is None:
            return
        if mask is None:
            self.last_action[:] = PREV_ACTION_RESET
        else:
            self.last_action[np.asarray(mask)] = PREV_ACTION_RESET
        if self.shadow is not None:
            self.shadow.reset(mask)

    def forward_norm(self, x) -> np.ndarray:
        """(N, OBS_DIM) features -> (N, 4) normalised actions in [-1, 1]."""
        h = (np.asarray(x, np.float32) - self.obs_mean) / self.obs_std
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = self._act(h @ W + b)
        z = h @ self.W[-1] + self.b[-1]
        return np.clip((1.0 + self.out_margin) * np.tanh(z), -1.0, 1.0)

    def forward(self, x) -> np.ndarray:
        """(N, OBS_DIM) features -> (N, 4) send_setpoint values."""
        return self.forward_norm(x).astype(np.float64) * self.act_scale + self.act_offset

    def act(self, log, target) -> np.ndarray:
        log = np.asarray(log, np.float64)
        if log.ndim == 1:
            log = log[None]
        if self.n != log.shape[0]:
            self._alloc(log.shape[0])
        target = np.asarray(target, np.float64)
        if self.obs_version < 3 and target.shape[-1] == 6:
            target = target[..., :3]                # v1/v2: position only (plan-track.md contract item 4)
        elif self.max_target_speed is not None and target.shape[-1] == 6:
            # v3 safety clamp (plan-track.md amendment A2): a marker velocity above the trained maximum is scaled
            # down to it (direction kept) for the network AND its shadow controller; a no-op within the training range
            sp = np.linalg.norm(target[..., 3:6], axis=-1, keepdims=True)
            if np.any(sp > self.max_target_speed):
                target = target.copy()
                target[..., 3:6] *= np.minimum(1.0, self.max_target_speed / np.maximum(sp, 1e-12))
        integ = None
        if self.shadow is not None:
            self.shadow.act(log, target)            # advances the integrators exactly as the expert would
            integ = self.shadow.integral_features()
        a = self.forward(build_obs(log, target, self.last_action, self.obs_version, integ))
        self.last_action = a.copy()
        return a


def file_sha256(path) -> str:
    """sha256 (hex) of a file's bytes (``warm_start_from`` in MLP #2's metadata)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def warm_start_v3(src, new_mean=None, new_std=None, max_target_speed: float = 0.5) -> dict:
    """v3 (MLP #2) parameter dict from a v2 model (MLP #1; ``src`` = npz path or params dict), plan-track.md "Warm
    start": W0 (23, H) -> (26, H) with 3 ZERO rows for the marker velocity, W1.., all biases copied; obs_mean/obs_std
    of the 23 old inputs kept (the copied weights depend on them), the 3 new ones = ``new_mean``/``new_std`` (from
    the new training data; default 0 / 1; they cannot change the output while the rows are zero). At this point the
    v3 network outputs exactly what the v2 one does for ANY marker velocity (the integrator features differ only if
    the marker moves: the v3 policy's shadow is a TrackingExpert). Metadata: the source's, plus task "track",
    obs_version 3, max_target_speed, warm_start_from = sha256 of the source file (None for a dict), git_free_hash."""
    from .obs import FEATURES_V3, OBS_DIM_V3
    src_path = None
    if isinstance(src, dict):
        p = {k: src[k] for k in src}
    else:
        src_path = str(src)
        with np.load(src_path, allow_pickle=False) as z:
            p = {k: z[k] for k in z.files}
    if int(np.asarray(p["obs_spec_version"])) != 2:
        raise ValueError("warm_start_v3 needs an obs spec v2 source model (MLP #1)")
    W0 = np.asarray(p["W0"], np.float32)
    out = {k: np.array(v, copy=True) for k, v in p.items() if k not in ("meta", "metadata_json")}
    out["W0"] = np.concatenate([W0, np.zeros((3, W0.shape[1]), np.float32)], axis=0)
    nm = np.zeros(3, np.float32) if new_mean is None else np.asarray(new_mean, np.float32).reshape(3)
    ns = np.ones(3, np.float32) if new_std is None else np.asarray(new_std, np.float32).reshape(3)
    out["obs_mean"] = np.concatenate([np.asarray(p["obs_mean"], np.float32), nm])
    out["obs_std"] = np.concatenate([np.asarray(p["obs_std"], np.float32), ns])
    out["obs_spec_version"] = np.int64(3)
    out["obs_dim"] = np.int64(OBS_DIM_V3)
    out["features"] = np.array(FEATURES_V3)
    md = json.loads(str(np.asarray(p["metadata_json"]))) if "metadata_json" in p else {}
    md.update(obs_version=3, task="track", max_target_speed=float(max_target_speed),
              warm_start_from=file_sha256(src_path) if src_path else None, obs_dim=OBS_DIM_V3,
              features=list(FEATURES_V3))
    md["git_free_hash"] = weights_hash(out)
    out["metadata_json"] = np.array(json.dumps(md))
    out["meta"] = np.array(json.dumps({"warm_start_v3": True, "source": src_path}))
    return out


__all__ = ["MLPPolicy", "weights_hash", "warm_start_v3", "file_sha256"]
