"""Behaviour-cloned MLP policy: 20 sensor features -> 128 -> 128 -> 3 autopilot commands.

The input width is whatever the checkpoint was trained on: its ``obs_fields`` list is stored with the
weights and ``BCPolicy`` picks exactly those columns out of the current ``to_vector`` output, so the
original 19-input model (``models/bc_mlp.pt``, before the ``baro_minus_gps/10`` feature was appended)
still loads and flies.

Named models (``MODELS``; used by ``env._make_policy``, demo.py, eval_bc.py and the UI server):
``bc_v1`` = models/bc_mlp.pt (19 inputs), ``bc_gps`` = models/bc_gps.pt (20 inputs),
``bc_dagger`` = models/bc_dagger.pt (BC+GPS refined with DAgger), ``bc_stack`` / ``bc_gru`` = memory models
(``bc_memory``, models/bc_stack.pt / bc_gru.pt), and ``bc`` = the best of them
(``BEST_MODEL``; falls back to the next one that exists on disk).

* ``build_model`` / ``train`` (PyTorch): input normalisation (train-set mean/std, stored as buffers in the
  model), tanh hidden layers (relu/silu selectable), tanh output scaled to each action's valid range, per-action normalised MSE
  (each command's error divided by that command's std in the training data, so the three actions weigh
  equally), AdamW (weight decay 0.05) with cosine LR decay, validation on held-out EPISODES.
* ``save_model`` / ``load_checkpoint``: ``models/bc_mlp.pt`` = {state_dict, normalisation, action ranges,
  field names, metrics, metadata} (plain tensors / Python types, loadable with ``weights_only=True``).
* ``BCPolicy``: drop-in for ``Autopilot`` (``act(obs, dt, marker)`` / ``reset(mask)``), NumPy-only forward
  pass on CPU (the weights are copied out of the checkpoint), batched, stateless.

Action ranges are the autopilot's own command envelope (``AutopilotGains``): bank +-45 deg, load factor
0-2.5 g, throttle 0-1 (the airframe accepts more - bank 60 deg, -1.5..4 g - but the expert never goes
there). The tanh output spans the range widened by ``OUT_MARGIN`` (5 %) on each side and is then clipped,
so saturated commands (full throttle, idle, bank limit), which the autopilot uses a lot, are reachable
exactly without driving the pre-activation to infinity.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .autopilot import AutopilotGains
from .sensors import OBS_VECTOR_FIELDS, to_vector

_G = AutopilotGains()
ACTION_FIELDS = ("bank_cmd_rad", "load_factor_cmd_g", "throttle")
ACTION_LOW = np.array([-_G.bank_max_rad, _G.n_cmd_min, 0.0], np.float32)
ACTION_HIGH = np.array([_G.bank_max_rad, _G.n_cmd_max, 1.0], np.float32)
OUT_MARGIN = 0.05
HIDDEN = (128, 128)
ACTIVATION = "tanh"
_NP_ACT = {"tanh": np.tanh, "relu": lambda h: np.maximum(h, 0.0), "silu": lambda h: h / (1.0 + np.exp(-h))}
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODELS = {                                      # name -> checkpoint (names only; never paths from clients)
    "bc_v1": os.path.join(MODELS_DIR, "bc_mlp.pt"),
    "bc_gps": os.path.join(MODELS_DIR, "bc_gps.pt"),
    "bc_dagger": os.path.join(MODELS_DIR, "bc_dagger.pt"),
    "bc_stack": os.path.join(MODELS_DIR, "bc_stack.pt"),     # memory: stacked frames + previous action (bc_memory)
    "bc_gru": os.path.join(MODELS_DIR, "bc_gru.pt"),         # memory: GRU (bc_memory)
}
MODEL_LABELS = {"bc_v1": "Network (BC)", "bc_gps": "Network (BC+GPS)", "bc_dagger": "Network (DAgger)",
                "bc_stack": "Network (memory: stacked)", "bc_gru": "Network (memory: GRU)"}
MODEL_ORDER = ("bc_v1", "bc_gps", "bc_dagger", "bc_stack", "bc_gru")   # display order
# "bc" = first of these whose file exists, ranked by closed-loop mean success over eval seeds 0 and 2026
# (plan.md "Findings - impl-memory"): stack 78.04 %, DAgger MLP 77.95 % (a statistical tie, paired diff
# +0.1 +- 0.6), GRU 72.9 %, BC+GPS 54.6 %, BC v1 44.6 %
BEST_ORDER = ("bc_stack", "bc_dagger", "bc_gru", "bc_gps", "bc_v1")


def best_model_name() -> str | None:
    return next((k for k in BEST_ORDER if os.path.exists(MODELS[k])), None)


def available_models() -> list[str]:
    """Named models whose checkpoint exists, in display order."""
    return [k for k in MODEL_ORDER if os.path.exists(MODELS[k])]


def resolve_model(name_or_path=None) -> str:
    """'bc' / None -> best existing model; a name from MODELS -> its path; anything else is used as a path."""
    if name_or_path in (None, "", "bc"):
        best = best_model_name()
        return MODELS[best] if best else MODELS["bc_v1"]
    return MODELS.get(name_or_path, name_or_path)


DEFAULT_MODEL_PATH = MODELS["bc_v1"]            # original 19-input model (kept for reference / tests)


# ================================================================================================
# PyTorch model
# ================================================================================================
def build_model(obs_mean, obs_std, hidden=HIDDEN, act_low=ACTION_LOW, act_high=ACTION_HIGH,
                out_margin=OUT_MARGIN, activation=ACTIVATION):
    """MLP whose input width is ``len(obs_mean)`` (20 = all of OBS_VECTOR_FIELDS, 19 = the v1 layout)."""
    import torch
    from torch import nn

    class BCMLP(nn.Module):
        def __init__(self):
            super().__init__()
            dims = (int(np.asarray(obs_mean).shape[0]),) + tuple(hidden)
            layers = []
            for a, b in zip(dims[:-1], dims[1:]):
                layers += [nn.Linear(a, b), {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}[activation]()]
            layers.append(nn.Linear(dims[-1], 3))
            self.net = nn.Sequential(*layers)
            f32 = lambda v: torch.as_tensor(np.asarray(v, np.float32))  # noqa: E731
            self.register_buffer("obs_mean", f32(obs_mean))
            self.register_buffer("obs_std", f32(obs_std))
            lo, hi = f32(act_low), f32(act_high)
            self.register_buffer("act_low", lo)
            self.register_buffer("act_high", hi)
            self.register_buffer("out_mid", (lo + hi) / 2)
            self.register_buffer("out_half", (hi - lo) / 2 * (1.0 + out_margin))

        def forward(self, x, noise: float = 0.0):   # x: raw (N, n_in) features -> unclipped actions (N, 3)
            xn = (x - self.obs_mean) / self.obs_std
            if noise > 0.0:                          # training-time input noise (in normalised units)
                xn = xn + noise * torch.randn_like(xn)
            z = self.net(xn)
            return self.out_mid + self.out_half * torch.tanh(z)

    return BCMLP()


def pick_device(pref: str = "auto"):
    import torch
    if pref != "auto":
        return torch.device(pref)
    # measured (torch 2.15, Apple Silicon, batch 4096): MPS 6.4 M samples/s vs CPU 2.4 M samples/s per train step
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def r2_score(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-column coefficient of determination."""
    sse = np.sum((pred - y) ** 2, axis=0, dtype=np.float64)
    sst = np.sum((y - y.mean(axis=0)) ** 2, axis=0, dtype=np.float64)
    return 1.0 - sse / np.maximum(sst, 1e-12)


def evaluate(model, x, y, act_std, batch: int = 65536) -> dict:
    """Per-action MSE (physical units), normalised MSE (/std^2) and R^2 of clipped predictions."""
    import torch
    dev = next(model.parameters()).device
    preds = []
    model.eval()
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            p = model(torch.as_tensor(x[i:i + batch], device=dev))
            preds.append(torch.minimum(torch.maximum(p, model.act_low), model.act_high).cpu().numpy())
    model.train()
    pred = np.concatenate(preds)
    mse = np.mean((pred - y) ** 2, axis=0, dtype=np.float64)
    return {"mse": mse.tolist(), "nmse": (mse / act_std.astype(np.float64) ** 2).tolist(),
            "nmse_mean": float(np.mean(mse / act_std ** 2)), "r2": r2_score(pred, y).tolist(),
            "mae": np.mean(np.abs(pred - y), axis=0, dtype=np.float64).tolist()}


def train(data: dict, epochs: int = 20, batch: int = 4096, lr: float = 3e-3, lr_min: float = 5e-5,
          weight_decay: float = 0.0, input_noise: float = 0.0, activation: str = ACTIVATION, val_frac: float = 0.1, seed: int = 0, device: str = "auto",
          drop_failed: bool = False, eval_subsample: int = 1_000_000, verbose: bool = True,
          n_inputs: int | None = None, init_model=None, x_dtype=np.float32):
    """Train the BC MLP on a ``bc_data`` dataset. Returns (model, info dict with metrics/history).

    ``n_inputs``: use only the first n feature columns (19 = the v1 layout without baro_minus_gps).
    ``init_model``: warm start - a torch module from ``load_model`` whose weights AND input normalisation
    are kept (fine-tuning on an aggregated dataset); default trains from scratch with fresh normalisation.
    """
    import torch
    from .bc_data import split_episodes

    torch.manual_seed(seed)
    dev = pick_device(device)
    tr, va = split_episodes(data, val_frac, seed)
    if drop_failed:   # optional: only successful (or still-running) flights in the TRAINING set
        ok_ep = (data["ep_outcome"] == 1) | (data["ep_outcome"] == 0)
        tr &= ok_ep[data["episode"]]
    n_in = int(n_inputs or data["obs"].shape[1])
    fields = [str(f) for f in data.get("obs_fields", OBS_VECTOR_FIELDS)][:n_in]
    x, y = data["obs"], data["action"]
    x_tr = np.ascontiguousarray(x[tr, :n_in], dtype=np.float32)
    y_tr = y[tr].astype(np.float32)
    x_va = np.ascontiguousarray(x[va, :n_in], dtype=np.float32)
    y_va = y[va].astype(np.float32)
    act_std = np.maximum(y_tr.std(axis=0, dtype=np.float64), 1e-3).astype(np.float32)
    if init_model is not None:
        model = init_model.to(dev)
        activation = getattr(init_model, "activation", activation)
        if model.obs_mean.shape[0] != n_in:
            raise ValueError(f"init_model has {model.obs_mean.shape[0]} inputs, data has {n_in}")
    else:
        obs_mean = x_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
        obs_std = np.maximum(x_tr.std(axis=0, dtype=np.float64), 1e-3).astype(np.float32)
        model = build_model(obs_mean, obs_std, activation=activation).to(dev)
    model.activation = activation
    model.obs_fields = fields
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = x_tr.shape[0]
    steps_per_epoch = n // batch
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=lr_min)
    X = torch.as_tensor(x_tr, device=dev)
    Y = torch.as_tensor(y_tr, device=dev)
    w = torch.as_tensor(1.0 / act_std, device=dev)
    rng = np.random.default_rng(seed)
    ev_tr = rng.choice(n, min(n, eval_subsample), replace=False)   # train metrics on a fixed subsample
    hist = []
    t0 = time.perf_counter()
    if verbose:
        print(f"train {n:,d} samples ({int(tr.sum()):,d} incl. filter) / val {x_va.shape[0]:,d} samples "
              f"from {len(np.unique(data['episode'][va]))} held-out flights; device {dev}; "
              f"{steps_per_epoch} steps/epoch x {epochs} epochs", flush=True)
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        run = 0.0
        for k in range(steps_per_epoch):
            idx = perm[k * batch:(k + 1) * batch]
            pred = model(X[idx], input_noise)
            loss = (((pred - Y[idx]) * w) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss.detach()) if (k % 50 == 0) else 0.0
        m_va = evaluate(model, x_va, y_va, act_std)
        rec = {"epoch": ep + 1, "train_loss_running": run / max(1, math.ceil(steps_per_epoch / 50)),
               "val_nmse": m_va["nmse_mean"], "val_r2": m_va["r2"], "time_s": time.perf_counter() - t0}
        hist.append(rec)
        if verbose:
            print(f"  epoch {ep + 1:3d}  train nMSE {rec['train_loss_running']:.4f}  val nMSE {rec['val_nmse']:.4f}  "
                  f"val R2 bank {m_va['r2'][0]:.3f} n {m_va['r2'][1]:.3f} thr {m_va['r2'][2]:.3f}  "
                  f"lr {sched.get_last_lr()[0]:.1e}  [{rec['time_s']:.0f}s]", flush=True)
    train_time = time.perf_counter() - t0
    m_tr = evaluate(model, x_tr[ev_tr], y_tr[ev_tr], act_std)
    m_va = evaluate(model, x_va, y_va, act_std)
    info = {
        "train": m_tr, "val": m_va, "history": hist, "act_std": act_std.tolist(),
        "train_time_s": train_time, "device": str(dev), "epochs": epochs, "batch": batch, "lr": lr, "weight_decay": weight_decay,
        "input_noise": input_noise,
        "n_train": int(n), "n_val": int(x_va.shape[0]),
        "n_val_episodes": int(len(np.unique(data["episode"][va]))), "drop_failed": drop_failed,
        "val_frac": val_frac, "seed": seed, "n_inputs": n_in, "warm_start": init_model is not None,
    }
    return model, info


def save_model(model, path, info: dict | None = None, extra: dict | None = None, obs_fields=None) -> None:
    import torch
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    n_in = int(sd["obs_mean"].shape[0])
    fields = list(obs_fields or getattr(model, "obs_fields", None) or OBS_VECTOR_FIELDS[:n_in])
    if len(fields) != n_in:
        raise ValueError(f"{len(fields)} obs_fields for a model with {n_in} inputs")
    ckpt = {
        "format": "skysim-bc-mlp-v1",
        "state_dict": sd,
        "hidden": list(HIDDEN),
        "activation": getattr(model, "activation", ACTIVATION),
        "out_margin": OUT_MARGIN,
        "obs_fields": [str(f) for f in fields],
        "action_fields": list(ACTION_FIELDS),
        "obs_mean": sd["obs_mean"], "obs_std": sd["obs_std"],
        "act_low": sd["act_low"], "act_high": sd["act_high"],
        "info": _plain(info or {}),
        "extra": _plain(extra or {}),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(ckpt, path)


def _plain(o):
    """Make metadata torch-weights_only friendly (only dict/list/str/float/int/bool/None)."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def load_checkpoint(path=None) -> dict:
    """Load a checkpoint by path or model name ('bc', 'bc_v1', 'bc_gps', 'bc_dagger'; None = 'bc')."""
    import torch
    return torch.load(resolve_model(path), map_location="cpu", weights_only=True)


def load_model(path=None):
    """Rebuild the torch module from a checkpoint (for fine-tuning / inspection)."""
    ck = load_checkpoint(path)
    sd = ck["state_dict"]
    m = build_model(sd["obs_mean"].numpy(), sd["obs_std"].numpy(), tuple(ck["hidden"]),
                    sd["act_low"].numpy(), sd["act_high"].numpy(), ck["out_margin"], ck.get("activation", "tanh"))
    m.activation = ck.get("activation", "tanh")
    m.obs_fields = list(ck["obs_fields"])
    m.load_state_dict(sd)
    return m, ck


# ================================================================================================
# NumPy inference wrapper (Autopilot-compatible)
# ================================================================================================
class BCPolicy:
    """Behaviour-cloned MLP with the ``Autopilot`` interface.

    ``act(obs, dt, marker=None) -> (N, 3)`` [bank_cmd, load_factor_cmd, throttle] (float64, clipped to the
    autopilot's command range), ``reset(mask=None)`` (no-op: the MLP is stateless - it has no loiter mode,
    wind / ice / baro-bias estimators or throttle integrator, unlike the autopilot). Forward pass is pure
    NumPy on CPU; works for any batch size N.

    ``path``: checkpoint path or model name (see ``MODELS``; None / 'bc' = best available). The checkpoint's
    ``obs_fields`` select the input columns from the current ``to_vector`` layout, so a 19-input (v1)
    model ignores the appended ``baro_minus_gps/10``. ``forward`` takes either the full current vector or
    exactly the checkpoint's own columns.
    """

    def __init__(self, path=None, n: int | None = None, checkpoint: dict | None = None):
        self.path = resolve_model(path) if checkpoint is None else path
        ck = checkpoint if checkpoint is not None else load_checkpoint(self.path)
        self.n = n
        fields = [str(f) for f in ck["obs_fields"]]
        missing = [f for f in fields if f not in OBS_VECTOR_FIELDS]
        if missing:
            raise ValueError(f"checkpoint {self.path} needs observation fields {missing} that sensors.to_vector "
                             f"no longer produces (current fields: {list(OBS_VECTOR_FIELDS)}); retrain it with "
                             f"train_bc.py on a freshly collected dataset")
        self.obs_fields = fields
        self.cols = np.array([OBS_VECTOR_FIELDS.index(f) for f in fields], np.int64)
        self._identity = len(fields) == len(OBS_VECTOR_FIELDS) and np.array_equal(self.cols, np.arange(len(fields)))
        sd = {k: np.asarray(v.numpy() if hasattr(v, "numpy") else v, np.float32) for k, v in ck["state_dict"].items()}
        lin = sorted({k.rsplit(".", 1)[0] for k in sd if k.startswith("net.") and k.endswith(".weight")},
                     key=lambda s: int(s.split(".")[1]))
        self.layers = [(sd[k + ".weight"].T.copy(), sd[k + ".bias"].copy()) for k in lin]
        self.mean, self.std = sd["obs_mean"], sd["obs_std"]
        self.low, self.high = sd["act_low"], sd["act_high"]
        self.mid, self.half = sd["out_mid"], sd["out_half"]
        self.info = ck.get("info", {})
        self.activation = ck.get("activation", "tanh")
        self._act = _NP_ACT[self.activation]
        self.debug: dict = {}

    def reset(self, mask=None) -> None:
        return None

    def forward(self, vec: np.ndarray) -> np.ndarray:
        """Raw feature matrix -> clipped (N,3) float32 actions. ``vec`` is either the full current
        ``to_vector`` output (N, len(OBS_VECTOR_FIELDS)) or already the checkpoint's columns (N, n_in)."""
        vec = np.asarray(vec, np.float32)
        if vec.shape[-1] == len(OBS_VECTOR_FIELDS) and not self._identity:
            vec = vec[..., self.cols]                       # full current vector -> this model's columns
        elif vec.shape[-1] != self.cols.size:
            raise ValueError(f"expected {self.cols.size} or {len(OBS_VECTOR_FIELDS)} features, got {vec.shape[-1]}")
        h = (vec - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = self._act(h)
        a = self.mid + self.half * np.tanh(h)
        return np.clip(a, self.low, self.high)

    def act(self, obs: dict, dt: float | None = None, marker=None) -> np.ndarray:
        marker = obs["marker"] if marker is None else marker
        vec = np.nan_to_num(to_vector(obs, marker), nan=0.0, posinf=0.0, neginf=0.0)
        return self.forward(vec).astype(np.float64)

    __call__ = act
