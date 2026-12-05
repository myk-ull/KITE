"""Behaviour-cloned pilots WITH MEMORY: a frame-stacked MLP and a small multi-rate GRU.

Why: the autopilot carries internal state that one observation does not reveal (see ``autopilot.py``):

    state            update / time constant                          what it drives
    baro_bias        EMA, alt_fuse_tau_s = 5 s (GPS at 5 Hz)          height (dz) for glide slope / loiter
    wind (2-D)       EMA, wind_tau_s = 8 s (frozen if pitot bad)      speed-to-fly, approach speed, turn radii
                                                                     (-> extend / loiter / fence geometry)
    turb_var         EMA of (nz - n_cmd_lag)^2, turb_tau_s = 3 s      stall margins, target speed, floor
    nz_f, n_cmd_lag  EMA, nz_tau_s = 0.3 s                            gust load, stall warning
    n_cmd_prev       previous load-factor command (1 step)            gust load, stall warning, n_cmd_lag
    thr_i            integrator, k_thr_i 0.03 /(m/s s), |.| <= 0.6     throttle (minutes to wind up fully)
    ice_est          integrator 0.015 /s while detector trips, melts   stall-speed estimate (whole flight)
                     0.02 /s when OAT > +1 C (no forgetting otherwise)
    loiter, dir      hysteresis mode (enter slope 11 deg, exit 6 deg)  bank (spiral), climb law; lasts 10-60 s
    extend           hysteresis mode (1.05 R on, 1.35 R off)          wings level; lasts a few s
    pitot_bad        hysteresis + 0.5 s suspicion timer               synthetic airspeed

So the useful history ranges from 0.3 s (load-factor filters) over 3-8 s (turbulence, baro bias, wind) to
the whole flight (ice estimate, loiter mode). The previous executed command is an input of both models:
the autopilot's own ``n_cmd_prev`` IS the previous command, and the previous throttle almost determines
the throttle integrator (thr = trim + P + I + feed-forward).

**StackPolicy** (``"skysim-bc-stack-v1"``): MLP on [x_t, a_{t-1}, x_t - x_{t-l} for l in LAGS], where x is the
20-feature ``to_vector`` output and LAGS are control steps (default 0.1, 0.2, 0.5, 1, 2, 4, 8 s:
log-spaced to cover the 0.3-8 s time constants with 7 frames). Before the first step of an episode the
history is the first observation (differences 0) - the same padding is used in training.

**GRUPolicy** (``"skysim-bc-gru-v1"``): e_t = tanh(W_e [x_t, a_{t-1}]) at 50 Hz; a GRU (hidden H) is updated
with e_t every ``every``-th control step (default 5 -> 10 Hz, so 10 s of history = 100 recurrent steps
for truncated BPTT, and a 5x cheaper recurrence on board); the head acts at 50 Hz on [e_t, h] (the most
recent GRU state; zero until the first update after a reset). The update phase is a global step counter
(not tied to the episode start) and training windows start at random offsets, so any phase works.

Both wrappers have the ``Autopilot`` / ``BCPolicy`` interface: ``act(obs, dt, marker)`` (batched NumPy,
float64 (N,3)), ``reset(mask)`` (clears history / hidden state / previous action only for masked envs),
plus ``step(vec)`` (one control step on a ready ``to_vector`` matrix; advances the state) and
``set_executed(a)`` (tell the policy which action was actually flown, e.g. in DAgger with beta > 0).
Inference is pure NumPy on CPU (weights copied out of the checkpoint).

Training data must be sequences: rows of one flight contiguous and at the full 50 Hz rate, with the
previously EXECUTED action per row (``prev_action``; ``NEUTRAL_PREV_ACTION`` on the first step of a
flight). ``add_prev_action`` derives it for the autopilot's own data (the expert executed its labels);
DAgger rollouts record the network's executed action (``dagger.rollout_scenario(..., env_stride=2,
record_prev_action=True)``).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .autopilot import AutopilotGains
from .bc_policy import (ACTION_FIELDS, ACTION_HIGH, ACTION_LOW, OUT_MARGIN, _plain, build_model, evaluate,
                        pick_device, r2_score)
from .sensors import OBS_VECTOR_FIELDS, to_vector

_G = AutopilotGains()
NEUTRAL_PREV_ACTION = np.array([0.0, 1.0, _G.thr_trim], np.float32)   # wings level, 1 g, trim throttle
DT_CONTROL = 1.0 / 50
STACK_LAGS = (5, 10, 25, 50, 100, 200, 400)          # control steps: 0.1 0.2 0.5 1 2 4 8 s
GRU_DEFAULTS = dict(enc=128, hidden=128, head=128, every=5)
FORMAT_STACK = "skysim-bc-stack-v1"
FORMAT_GRU = "skysim-bc-gru-v1"


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))          # overflow-free


# ================================================================================================
# sequence bookkeeping
# ================================================================================================
def episode_starts(episode: np.ndarray) -> np.ndarray:
    """Bool per row: first row of a flight (rows of one flight must be contiguous)."""
    e = np.asarray(episode)
    s = np.ones(e.shape[0], bool)
    s[1:] = e[1:] != e[:-1]
    return s


def episode_pos(episode: np.ndarray) -> np.ndarray:
    """Index of each row within its flight (0 at the flight's first row)."""
    s = episode_starts(episode)
    first = np.maximum.accumulate(np.where(s, np.arange(s.size), 0))
    return (np.arange(s.size) - first).astype(np.int32)


def check_sequences(data: dict, dt: float = DT_CONTROL) -> None:
    """Raise unless every flight's rows are contiguous and spaced exactly one control step apart."""
    e, t = data["episode"], data["t"]
    s = episode_starts(e)
    if np.unique(e[s]).size != int(s.sum()):
        raise ValueError("rows of a flight are not contiguous (episode ids reappear)")
    d = np.diff(t)[~s[1:]]
    if d.size and np.max(np.abs(d - dt)) > 1e-3:
        raise ValueError(f"rows are not at the full control rate (dt {np.unique(np.round(d, 4))[:5]}); memory "
                         f"models need full-rate sequences (dagger: stride 1)")


def add_prev_action(data: dict) -> dict:
    """``prev_action`` for expert data: the previous row's label (the expert executed it), neutral at flight start."""
    pa = np.empty_like(data["action"], dtype=np.float32)
    pa[1:] = data["action"][:-1]
    pa[episode_starts(data["episode"])] = NEUTRAL_PREV_ACTION
    data["prev_action"] = pa
    return data


# ================================================================================================
# torch models
# ================================================================================================
def build_stack_model(in_mean, in_std, hidden=(128, 128), activation="tanh"):
    """The stacked-frame model is the BC MLP (bc_policy.build_model) on the wider stacked input."""
    return build_model(in_mean, in_std, hidden=hidden, activation=activation)


def build_gru_model(in_mean, in_std, enc=128, hidden=64, head=128, every=5, act_low=ACTION_LOW,
                    act_high=ACTION_HIGH, out_margin=OUT_MARGIN, use_prev_action=True):
    import torch
    from torch import nn

    class BCGRU(nn.Module):
        def __init__(self):
            super().__init__()
            n_in = int(np.asarray(in_mean).shape[0])
            self.every, self.hidden = int(every), int(hidden)
            self.use_prev_action = bool(use_prev_action)
            self.enc = nn.Linear(n_in, enc)
            self.gru_ih = nn.Linear(enc, 3 * hidden)
            self.gru_hh = nn.Linear(hidden, 3 * hidden)
            self.head1 = nn.Linear(enc + hidden, head)
            self.head2 = nn.Linear(head, 3)
            with torch.no_grad():                    # update gate biased towards "keep" -> longer memory at init
                self.gru_ih.bias[hidden:2 * hidden] += 1.0
            f32 = lambda v: torch.as_tensor(np.asarray(v, np.float32))  # noqa: E731
            self.register_buffer("in_mean", f32(in_mean))
            self.register_buffer("in_std", f32(in_std))
            lo, hi = f32(act_low), f32(act_high)
            self.register_buffer("act_low", lo)
            self.register_buffer("act_high", hi)
            self.register_buffer("out_mid", (lo + hi) / 2)
            self.register_buffer("out_half", (hi - lo) / 2 * (1.0 + out_margin))

        def encode(self, x):                          # raw (.., 23) -> (.., enc)
            if not self.use_prev_action:              # previous-action input replaced by the neutral action
                x = torch.cat([x[..., :-3], torch.as_tensor(NEUTRAL_PREV_ACTION, device=x.device).expand(
                    *x.shape[:-1], 3)], -1)
            return torch.tanh(self.enc((x - self.in_mean) / self.in_std))

        def cell(self, gi, h):
            H = self.hidden
            gh = self.gru_hh(h)
            r = torch.sigmoid(gi[:, :H] + gh[:, :H])
            z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
            n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            return (1.0 - z) * n + z * h

        def head(self, e, h):
            return self.out_mid + self.out_half * torch.tanh(self.head2(torch.tanh(self.head1(torch.cat([e, h], -1)))))

        def forward_seq(self, x, start, burn: int = 0):
            """x (B, L, 23) raw 50 Hz inputs of a window, start (B, L) bool = first row of a flight.
            The GRU starts from zero at the window start and is updated at window rows 0, every, 2 every, ...;
            its state is zeroed before an update if a flight started since the previous update, and the head
            at row k uses the latest update at or before k (zero if a flight started after that update).
            The first ``burn`` rows (multiple of ``every``) are run without gradient and get no output.
            Returns unclipped actions (B, L - burn, 3)."""
            B, L, _ = x.shape
            ev = self.every
            if L % ev or burn % ev:
                raise ValueError(f"window ({L}) and burn-in ({burn}) must be multiples of every={ev}")
            c = torch.cumsum(start.to(torch.int32), 1)                 # flight counter per row
            cu = c[:, ::ev]                                            # at update rows
            keep = torch.ones_like(cu, dtype=x.dtype)
            keep[:, 1:] = (cu[:, 1:] == cu[:, :-1]).to(x.dtype)
            h = x.new_zeros(B, self.hidden)
            pb = burn // ev
            if pb:
                with torch.no_grad():
                    gi = self.gru_ih(self.encode(x[:, :burn:ev]))
                    for j in range(pb):
                        h = self.cell(gi[:, j], h * keep[:, j, None])
            e = self.encode(x[:, burn:])
            gi = self.gru_ih(e[:, ::ev])
            hs = []
            for j in range(gi.shape[1]):
                h = self.cell(gi[:, j], h * keep[:, pb + j, None])
                hs.append(h)
            hs = torch.stack(hs, 1).repeat_interleave(ev, 1)           # (B, L - burn, H)
            valid = (c[:, burn:] == cu[:, pb:].repeat_interleave(ev, 1)).to(x.dtype)
            return self.head(e, hs * valid[..., None])

    return BCGRU()


# ================================================================================================
# training
# ================================================================================================
class _Seq:
    """Aggregate dataset for training, kept in HOST memory as zero-copy torch views of the NumPy arrays
    (X (M,20), PA (M,3), Y (M,3), per-row flight position / start, train mask); batches are gathered on the
    CPU and moved to the training device one at a time, so the dataset is never duplicated on the device."""

    def __init__(self, data, dev, val_frac, seed, cols):
        import torch
        from .bc_data import split_episodes
        check_sequences(data)
        if "prev_action" not in data:
            raise ValueError("dataset has no prev_action column (use add_prev_action / record_prev_action)")
        self.tr, self.va = split_episodes(data, val_frac, seed)
        self.M = data["obs"].shape[0]
        obs = data["obs"] if np.array_equal(cols, np.arange(data["obs"].shape[1])) else data["obs"][:, cols]
        self.X = torch.from_numpy(np.ascontiguousarray(obs, np.float32))
        self.PA = torch.from_numpy(np.ascontiguousarray(data["prev_action"], np.float32))
        self.Y = torch.from_numpy(np.ascontiguousarray(data["action"], np.float32))
        self.pos_np = episode_pos(data["episode"])
        self.start_np = self.pos_np == 0
        self.pos = torch.from_numpy(self.pos_np)
        self.start = torch.from_numpy(self.start_np)
        self.trm = torch.from_numpy(self.tr)
        self.y_np = data["action"]
        self.n_val_ep = int(len(np.unique(data["episode"][self.va])))
        self.dev = dev


def _free(S) -> None:
    """Drop the dataset views and return cached MPS/CUDA memory (it otherwise stays allocated into the next
    DAgger round)."""
    import torch
    for k in ("X", "PA", "Y", "pos", "start", "trm"):
        setattr(S, k, None)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _act_std(y):
    return np.maximum(y.std(axis=0, dtype=np.float64), 1e-3).astype(np.float32)


def stack_features(X, PA, pos, idx, lags, use_prev_action: bool = True):
    """Stacked input rows for row indices ``idx`` (torch): [x_t, a_{t-1}, x_t - x_{t-l} ...] (history
    padded with the flight's first row; a_{t-1} replaced by the neutral action if not ``use_prev_action``)."""
    import torch
    cur = X[idx]
    pa = PA[idx] if use_prev_action else torch.as_tensor(NEUTRAL_PREV_ACTION, device=X.device).expand(idx.shape[0], 3)
    parts = [cur, pa]
    p = pos[idx].to(idx.dtype)
    for l in lags:
        parts.append(cur - X[idx - torch.clamp(p, max=int(l))])
    return torch.cat(parts, 1)


def stack_input_fields(obs_fields, lags) -> list[str]:
    return (list(obs_fields) + [f"prev_{a}" for a in ACTION_FIELDS]
            + [f"d{l * DT_CONTROL:g}s:{f}" for l in lags for f in obs_fields])


def _lr_sched(opt, total, lr_min):
    import torch
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total), eta_min=lr_min)


def train_stack(data: dict, lags=STACK_LAGS, epochs: int = 10, batch: int = 2048, lr: float = 2e-3,
                lr_min: float = 5e-5, weight_decay: float = 0.05, hidden=(128, 128), val_frac: float = 0.1,
                seed: int = 0, device: str = "auto", verbose: bool = True, eval_subsample: int = 1_000_000,
                use_prev_action: bool = True):
    """Train the stacked-frame MLP (same recipe as bc_policy.train) on full-rate sequence data."""
    import torch
    torch.manual_seed(seed)
    dev = pick_device(device)
    lags = tuple(int(l) for l in lags)
    fields = [str(f) for f in data.get("obs_fields", OBS_VECTOR_FIELDS)]
    cols = np.arange(len(fields))
    S = _Seq(data, dev, val_frac, seed, cols)
    rng = np.random.default_rng(seed)
    tr_idx = np.flatnonzero(S.tr)
    va_idx = np.flatnonzero(S.va)
    feat = lambda ix: stack_features(S.X, S.PA, S.pos, ix, lags, use_prev_action).to(dev)  # noqa: E731
    with torch.no_grad():
        smp = torch.as_tensor(rng.choice(tr_idx, min(tr_idx.size, 200_000), replace=False))
        f = feat(smp).cpu().double()
        in_mean = f.mean(0).float().cpu().numpy()
        in_std = torch.clamp(f.std(0), min=1e-3).float().cpu().numpy()
        del f
    y_tr = data["action"][tr_idx]
    act_std = _act_std(y_tr)
    model = build_stack_model(in_mean, in_std, hidden=hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    spe = tr_idx.size // batch
    sched = _lr_sched(opt, epochs * spe, lr_min)
    w = torch.as_tensor(1.0 / act_std, device=dev)
    TR = torch.as_tensor(tr_idx)
    hist = []
    t0 = time.perf_counter()
    if verbose:
        print(f"stack: train {tr_idx.size:,d} / val {va_idx.size:,d} rows ({S.n_val_ep} held-out flights), "
              f"{len(in_mean)} inputs, lags {lags}, device {dev}, {spe} steps/epoch x {epochs}", flush=True)

    def predict(idx_np):
        out = []
        model.eval()
        with torch.no_grad():
            for i in range(0, idx_np.size, 65536):
                ix = torch.as_tensor(idx_np[i:i + 65536])
                p = model(feat(ix))
                out.append(torch.minimum(torch.maximum(p, model.act_low), model.act_high).cpu().numpy())
        model.train()
        return np.concatenate(out)

    for ep in range(epochs):
        perm = TR[torch.randperm(TR.shape[0])]
        run = 0.0
        for k in range(spe):
            ix = perm[k * batch:(k + 1) * batch]
            loss = (((model(feat(ix)) - S.Y[ix].to(dev)) * w) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if k % 50 == 0:
                run += float(loss.detach())
        m_va = _metrics(predict(va_idx), S.y_np[va_idx], act_std)
        hist.append({"epoch": ep + 1, "train_loss_running": run / max(1, math.ceil(spe / 50)),
                     "val_nmse": m_va["nmse_mean"], "val_r2": m_va["r2"], "time_s": time.perf_counter() - t0})
        if verbose:
            _print_epoch(hist[-1], sched)
    train_time = time.perf_counter() - t0
    ev_tr = rng.choice(tr_idx, min(tr_idx.size, eval_subsample), replace=False)
    info = {"train": _metrics(predict(ev_tr), S.y_np[ev_tr], act_std), "val": _metrics(predict(va_idx), S.y_np[va_idx], act_std),
            "history": hist, "act_std": act_std.tolist(), "train_time_s": train_time, "device": str(dev),
            "epochs": epochs, "batch": batch, "lr": lr, "weight_decay": weight_decay, "n_train": int(tr_idx.size),
            "n_val": int(va_idx.size), "n_val_episodes": S.n_val_ep, "val_frac": val_frac, "seed": seed,
            "arch": "stack", "lags": list(lags), "use_prev_action": use_prev_action}
    model.obs_fields, model.lags, model.activation, model.hidden_sizes = fields, lags, "tanh", tuple(hidden)
    model.use_prev_action = use_prev_action
    _free(S)
    return model, info


def _metrics(pred, y, act_std):
    mse = np.mean((pred - y) ** 2, axis=0, dtype=np.float64)
    return {"mse": mse.tolist(), "nmse": (mse / act_std.astype(np.float64) ** 2).tolist(),
            "nmse_mean": float(np.mean(mse / act_std ** 2)), "r2": r2_score(pred, y).tolist(),
            "mae": np.mean(np.abs(pred - y), axis=0, dtype=np.float64).tolist()}


def _print_epoch(rec, sched):
    print(f"  epoch {rec['epoch']:3d}  train nMSE {rec['train_loss_running']:.4f}  val nMSE {rec['val_nmse']:.4f}  "
          f"val R2 bank {rec['val_r2'][0]:.3f} n {rec['val_r2'][1]:.3f} thr {rec['val_r2'][2]:.3f}  "
          f"lr {sched.get_last_lr()[0]:.1e}  [{rec['time_s']:.0f}s]", flush=True)


def gru_predict_rows(model, S: "_Seq", rows: np.ndarray, streams: int = 256, group: int = 16) -> np.ndarray:
    """Clipped predictions for ``rows`` (whole flights, in order), flown as ``streams`` parallel streams of
    whole flights with the deployment semantics (hidden state reset at every flight start, cold start at the
    stream start - which is always a flight start)."""
    import torch
    rows = np.asarray(rows)
    ev = model.every
    Lr = rows.size
    st = S.start_np[rows].copy()
    st[0] = True
    fs = np.flatnonzero(st)                                    # flight starts within `rows`
    cuts = np.unique(fs[np.minimum(np.searchsorted(fs, np.arange(streams) * Lr / streams), fs.size - 1)])
    bounds = np.append(cuts, Lr)
    segs = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    Ls = int(math.ceil(max(b - a for a, b in segs) / ev) * ev)
    out = np.zeros((Lr, 3), np.float32)
    model.eval()
    with torch.no_grad():
        for g in range(0, len(segs), group):
            sg = segs[g:g + group]
            idx = np.zeros((len(sg), Ls), np.int64)
            msk = np.zeros((len(sg), Ls), bool)
            for i, (a, b) in enumerate(sg):
                idx[i, :b - a] = rows[a:b]
                idx[i, b - a:] = rows[b - 1]
                msk[i, :b - a] = True
            ix = torch.as_tensor(idx)
            x = torch.cat([S.X[ix], S.PA[ix]], -1).to(S.dev)
            stt = S.start[ix].clone()
            stt[:, 0] = True
            stt = stt.to(S.dev)
            p = model.forward_seq(x, stt)
            p = torch.minimum(torch.maximum(p, model.act_low), model.act_high).cpu().numpy()
            for i, (a, b) in enumerate(sg):
                out[a:b] = p[i, :b - a]
    model.train()
    return out


def train_gru(data: dict, enc: int = 128, hidden: int = 128, head: int = 128, every: int = 5, epochs: int = 10,
              windows: int = 64, burn_s: float = 10.0, win_s: float = 5.0, lr: float = 3e-3, lr_min: float = 5e-5,
              weight_decay: float = 0.01, clip: float = 1.0, val_frac: float = 0.1, seed: int = 0,
              device: str = "auto", verbose: bool = True, eval_subsample: int = 1_000_000,
              use_prev_action: bool = True):
    """Truncated BPTT on random windows of the flat (env-major, flight-contiguous) row stream: each window is
    ``burn_s`` of burn-in (GRU state warmed without gradient / loss) + ``win_s`` with loss; flights that start
    inside a window reset the state exactly as ``GRUPolicy.reset`` does. One epoch = as many loss rows as
    training rows. Loss only on rows of training flights."""
    import torch
    torch.manual_seed(seed)
    dev = pick_device(device)
    fields = [str(f) for f in data.get("obs_fields", OBS_VECTOR_FIELDS)]
    S = _Seq(data, dev, val_frac, seed, np.arange(len(fields)))
    rng = np.random.default_rng(seed)
    tr_idx = np.flatnonzero(S.tr)
    va_idx = np.flatnonzero(S.va)
    burn = int(round(burn_s / DT_CONTROL / every)) * every
    wl = int(round(win_s / DT_CONTROL / every)) * every
    L = burn + wl
    xin = np.concatenate([data["obs"][tr_idx[:: max(1, tr_idx.size // 1_000_000)]],
                          data["prev_action"][tr_idx[:: max(1, tr_idx.size // 1_000_000)]]], 1).astype(np.float64)
    in_mean = xin.mean(0).astype(np.float32)
    in_std = np.maximum(xin.std(0), 1e-3).astype(np.float32)
    act_std = _act_std(data["action"][tr_idx])
    if not use_prev_action:
        in_mean[-3:], in_std[-3:] = NEUTRAL_PREV_ACTION, 1.0
    model = build_gru_model(in_mean, in_std, enc=enc, hidden=hidden, head=head, every=every,
                            use_prev_action=use_prev_action).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    spe = max(1, tr_idx.size // (windows * wl))
    sched = _lr_sched(opt, epochs * spe, lr_min)
    w = torch.as_tensor(1.0 / act_std, device=dev)
    ar = torch.arange(L)
    hist = []
    t0 = time.perf_counter()
    if verbose:
        print(f"gru: train {tr_idx.size:,d} / val {va_idx.size:,d} rows ({S.n_val_ep} held-out flights); enc {enc} "
              f"GRU {hidden} @ {50 // every} Hz head {head}; windows {windows} x ({burn} burn-in + {wl}) rows; "
              f"device {dev}; {spe} steps/epoch x {epochs}", flush=True)
    for ep in range(epochs):
        run = 0.0
        for k in range(spe):
            c0 = torch.as_tensor(rng.integers(0, S.M - L, windows))
            ix = c0[:, None] + ar[None, :]
            x = torch.cat([S.X[ix], S.PA[ix]], -1).to(dev)
            pred = model.forward_seq(x, S.start[ix].to(dev), burn=burn)
            ixl = ix[:, burn:]
            m = S.trm[ixl].to(dev, x.dtype)
            loss = ((((pred - S.Y[ixl].to(dev)) * w) ** 2).mean(-1) * m).sum() / torch.clamp(m.sum(), min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            if k % 10 == 0:
                run += float(loss.detach())
        m_va = _metrics(gru_predict_rows(model, S, va_idx), S.y_np[va_idx], act_std)
        hist.append({"epoch": ep + 1, "train_loss_running": run / max(1, math.ceil(spe / 10)),
                     "val_nmse": m_va["nmse_mean"], "val_r2": m_va["r2"], "time_s": time.perf_counter() - t0})
        if verbose:
            _print_epoch(hist[-1], sched)
    train_time = time.perf_counter() - t0
    # train metrics on whole training flights (a prefix of the training rows, ~eval_subsample rows)
    ev_tr = tr_idx[:eval_subsample]
    ev_tr = ev_tr[: np.flatnonzero(S.start_np[ev_tr])[-1]] if S.start_np[ev_tr].sum() > 1 else ev_tr
    info = {"train": _metrics(gru_predict_rows(model, S, ev_tr), S.y_np[ev_tr], act_std),
            "val": _metrics(gru_predict_rows(model, S, va_idx), S.y_np[va_idx], act_std),
            "history": hist, "act_std": act_std.tolist(), "train_time_s": train_time, "device": str(dev),
            "epochs": epochs, "windows": windows, "burn_rows": burn, "win_rows": wl, "lr": lr,
            "weight_decay": weight_decay, "clip": clip, "n_train": int(tr_idx.size), "n_val": int(va_idx.size),
            "n_val_episodes": S.n_val_ep, "val_frac": val_frac, "seed": seed, "arch": "gru",
            "use_prev_action": use_prev_action}
    model.obs_fields = fields
    model.cfg = dict(enc=enc, hidden=hidden, head=head, every=every)
    _free(S)
    return model, info


# ================================================================================================
# checkpoints
# ================================================================================================
def save_memory_model(model, path, info: dict | None = None, extra: dict | None = None) -> None:
    """Stack: format skysim-bc-stack-v1 (+ lags, hidden); GRU: skysim-bc-gru-v1 (+ enc/hidden/head/every).
    Both store the state_dict incl. input normalisation and action ranges, the 20 base obs_fields, the
    action fields and the neutral previous action; loadable with ``torch.load(weights_only=True)``."""
    import torch
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    fields = [str(f) for f in model.obs_fields]
    common = {"state_dict": sd, "obs_fields": fields, "action_fields": list(ACTION_FIELDS),
              "act_low": sd["act_low"], "act_high": sd["act_high"], "out_margin": OUT_MARGIN,
              "neutral_prev_action": NEUTRAL_PREV_ACTION.tolist(), "dt_control": DT_CONTROL,
              "info": _plain(info or {}), "extra": _plain(extra or {})}
    if hasattr(model, "lags"):
        ck = {"format": FORMAT_STACK, "arch": "stack", "lags": [int(l) for l in model.lags],
              "use_prev_action": bool(getattr(model, "use_prev_action", True)),
              "hidden": list(model.hidden_sizes), "activation": model.activation,
              "input_fields": stack_input_fields(fields, model.lags), **common}
    else:
        ck = {"format": FORMAT_GRU, "arch": "gru", **{k: int(v) for k, v in model.cfg.items()},
              "use_prev_action": bool(model.use_prev_action),
              "input_fields": fields + [f"prev_{a}" for a in ACTION_FIELDS], **common}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(ck, path)


def load_memory_model(path):
    """Rebuild the torch module (stack or GRU) from a checkpoint."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True) if not isinstance(path, dict) else path
    sd = ck["state_dict"]
    if ck["format"] == FORMAT_STACK:
        m = build_stack_model(sd["obs_mean"].numpy(), sd["obs_std"].numpy(), tuple(ck["hidden"]), ck["activation"])
        m.lags, m.hidden_sizes, m.activation = tuple(ck["lags"]), tuple(ck["hidden"]), ck["activation"]
        m.use_prev_action = bool(ck.get("use_prev_action", True))
    elif ck["format"] == FORMAT_GRU:
        m = build_gru_model(sd["in_mean"].numpy(), sd["in_std"].numpy(), ck["enc"], ck["hidden"], ck["head"],
                            ck["every"], use_prev_action=ck.get("use_prev_action", True))
        m.cfg = {k: ck[k] for k in ("enc", "hidden", "head", "every")}
    else:
        raise ValueError(f"not a memory-model checkpoint: {ck.get('format')}")
    m.obs_fields = list(ck["obs_fields"])
    m.load_state_dict(sd)
    return m, ck


# ================================================================================================
# NumPy inference wrappers (Autopilot-compatible, stateful)
# ================================================================================================
class _MemoryPolicyBase:
    stateful = True

    def _init_common(self, path, ck):
        self.path = path
        self.info = ck.get("info", {})
        fields = [str(f) for f in ck["obs_fields"]]
        missing = [f for f in fields if f not in OBS_VECTOR_FIELDS]
        if missing:
            raise ValueError(f"checkpoint {path} needs observation fields {missing} that sensors.to_vector no longer "
                             f"produces (current fields: {list(OBS_VECTOR_FIELDS)})")
        self.obs_fields = fields
        self.cols = np.array([OBS_VECTOR_FIELDS.index(f) for f in fields], np.int64)
        self._identity = len(fields) == len(OBS_VECTOR_FIELDS) and np.array_equal(self.cols, np.arange(len(fields)))
        self.neutral = np.asarray(ck.get("neutral_prev_action", NEUTRAL_PREV_ACTION), np.float32)
        sd = {k: np.asarray(v.numpy() if hasattr(v, "numpy") else v, np.float32) for k, v in ck["state_dict"].items()}
        self.low, self.high = sd["act_low"], sd["act_high"]
        self.mid, self.half = sd["out_mid"], sd["out_half"]
        self.n = None
        self.prev_a = None
        self.debug: dict = {}
        return sd

    def _cols(self, vec):
        vec = np.asarray(vec, np.float32)
        if vec.shape[-1] == len(OBS_VECTOR_FIELDS) and not self._identity:
            return vec[:, self.cols]
        if vec.shape[-1] != self.cols.size:
            raise ValueError(f"expected {self.cols.size} or {len(OBS_VECTOR_FIELDS)} features, got {vec.shape[-1]}")
        return vec

    def _mask(self, mask):
        return np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)

    def set_executed(self, a) -> None:
        """The action actually flown this step (default: the policy's own output)."""
        self.prev_a = np.asarray(a, np.float32).copy()

    def act(self, obs: dict, dt: float | None = None, marker=None) -> np.ndarray:
        marker = obs["marker"] if marker is None else marker
        vec = np.nan_to_num(to_vector(obs, marker), nan=0.0, posinf=0.0, neginf=0.0)
        return self.step(vec).astype(np.float64)

    __call__ = act

    def _out(self, z):
        return np.clip(self.mid + self.half * np.tanh(z), self.low, self.high)


class StackPolicy(_MemoryPolicyBase):
    """Frame-stacked MLP: input [x_t, a_{t-1}, x_t - x_{t-l} (l in lags)]; ring buffer of the last max(lags)
    observations per env (filled with the first observation after a reset)."""

    def __init__(self, path=None, n: int | None = None, checkpoint: dict | None = None):
        import torch
        ck = checkpoint if checkpoint is not None else torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("format") != FORMAT_STACK:
            raise ValueError(f"{path}: not a stacked-frame checkpoint ({ck.get('format')})")
        sd = self._init_common(path, ck)
        self.lags = np.array(ck["lags"], np.int64)
        self.use_prev_action = bool(ck.get("use_prev_action", True))
        lin = sorted({k.rsplit(".", 1)[0] for k in sd if k.startswith("net.") and k.endswith(".weight")},
                     key=lambda s: int(s.split(".")[1]))
        self.layers = [(sd[k + ".weight"].T.copy(), sd[k + ".bias"].copy()) for k in lin]
        self.mean, self.std = sd["obs_mean"], sd["obs_std"]
        self.size = int(self.lags.max(initial=0)) + 1
        self.ring = None
        if n:
            self._alloc(n)

    def _alloc(self, n):
        self.n = n
        self.ring = np.zeros((self.size, n, self.cols.size), np.float32)
        self.ptr = 0
        self.fresh = np.ones(n, bool)
        self.prev_a = np.tile(self.neutral, (n, 1))

    def reset(self, mask=None) -> None:
        if self.ring is None:
            return None
        m = self._mask(mask)
        self.fresh[m] = True
        self.prev_a[m] = self.neutral
        return None

    def step(self, vec: np.ndarray) -> np.ndarray:
        vec = self._cols(vec)
        if self.ring is None or vec.shape[0] != self.n:
            self._alloc(vec.shape[0])
        self.ptr = (self.ptr + 1) % self.size
        self.ring[self.ptr] = vec
        if self.fresh.any():
            self.ring[:, self.fresh] = vec[self.fresh]
            self.fresh[:] = False
        hist = [vec - self.ring[(self.ptr - l) % self.size] for l in self.lags]
        pa = self.prev_a if self.use_prev_action else np.broadcast_to(self.neutral, self.prev_a.shape)
        h = (np.concatenate([vec, pa] + hist, axis=1) - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        a = self._out(h).astype(np.float32)
        self.prev_a = a.copy()
        return a


class GRUPolicy(_MemoryPolicyBase):
    """Encoder -> GRU (updated every ``every`` control steps) -> head at 50 Hz on [encoding, GRU state]."""

    def __init__(self, path=None, n: int | None = None, checkpoint: dict | None = None):
        import torch
        ck = checkpoint if checkpoint is not None else torch.load(path, map_location="cpu", weights_only=True)
        if ck.get("format") != FORMAT_GRU:
            raise ValueError(f"{path}: not a GRU checkpoint ({ck.get('format')})")
        sd = self._init_common(path, ck)
        self.every, self.H = int(ck["every"]), int(ck["hidden"])
        self.use_prev_action = bool(ck.get("use_prev_action", True))
        T = lambda k: sd[k + ".weight"].T.copy()  # noqa: E731
        self.We, self.be = T("enc"), sd["enc.bias"]
        self.Wi, self.bi = T("gru_ih"), sd["gru_ih.bias"]
        self.Wh, self.bh = T("gru_hh"), sd["gru_hh.bias"]
        self.W1, self.b1 = T("head1"), sd["head1.bias"]
        self.W2, self.b2 = T("head2"), sd["head2.bias"]
        self.mean, self.std = sd["in_mean"], sd["in_std"]
        self.h = None
        if n:
            self._alloc(n)

    def _alloc(self, n):
        self.n = n
        self.h = np.zeros((n, self.H), np.float32)
        self.count = 0
        self.prev_a = np.tile(self.neutral, (n, 1))

    def reset(self, mask=None) -> None:
        if self.h is None:
            return None
        m = self._mask(mask)
        self.h[m] = 0.0
        self.prev_a[m] = self.neutral
        return None

    def step(self, vec: np.ndarray) -> np.ndarray:
        vec = self._cols(vec)
        if self.h is None or vec.shape[0] != self.n:
            self._alloc(vec.shape[0])
        pa = self.prev_a if self.use_prev_action else np.broadcast_to(self.neutral, self.prev_a.shape)
        e = np.tanh(((np.concatenate([vec, pa], axis=1) - self.mean) / self.std) @ self.We + self.be)
        if self.count % self.every == 0:
            H = self.H
            gi = e @ self.Wi + self.bi
            gh = self.h @ self.Wh + self.bh
            r = _sigmoid(gi[:, :H] + gh[:, :H])
            z = _sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
            nn_ = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            self.h = ((1.0 - z) * nn_ + z * self.h).astype(np.float32)
        self.count += 1
        z = np.tanh(np.concatenate([e, self.h], axis=1) @ self.W1 + self.b1) @ self.W2 + self.b2
        a = self._out(z).astype(np.float32)
        self.prev_a = a.copy()
        return a


def load_policy(path, n: int | None = None):
    """Any checkpoint (MLP / stacked / GRU) -> its NumPy policy wrapper (dispatch on the 'format' field)."""
    import torch
    from .bc_policy import BCPolicy, resolve_model
    p = resolve_model(path)
    ck = torch.load(p, map_location="cpu", weights_only=True)
    fmt = ck.get("format")
    if fmt == FORMAT_STACK:
        return StackPolicy(p, n=n, checkpoint=ck)
    if fmt == FORMAT_GRU:
        return GRUPolicy(p, n=n, checkpoint=ck)
    return BCPolicy(p, n=n, checkpoint=ck)


def model_cost(ck_or_policy) -> dict:
    """Parameter count and multiply-add FLOPs (2 per MAC) per 50 Hz control step (GRU: averaged over its rate)."""
    pol = ck_or_policy
    if isinstance(pol, StackPolicy) or hasattr(pol, "layers"):
        params = sum(W.size + b.size for W, b in pol.layers)
        flops = sum(2 * W.size for W, _ in pol.layers)
        return {"params": int(params), "flops_per_step": int(flops), "state_floats": int(
            getattr(pol, "size", 0) * pol.cols.size + (3 if isinstance(pol, StackPolicy) else 0))}
    if isinstance(pol, GRUPolicy):
        mats = [pol.We, pol.Wi, pol.Wh, pol.W1, pol.W2]
        params = sum(W.size for W in mats) + sum(b.size for b in (pol.be, pol.bi, pol.bh, pol.b1, pol.b2))
        fast = 2 * (pol.We.size + pol.W1.size + pol.W2.size)
        slow = 2 * (pol.Wi.size + pol.Wh.size)
        return {"params": int(params), "flops_per_step": int(fast + slow / pol.every),
                "flops_update_step": int(fast + slow), "state_floats": int(pol.H + 3)}
    raise TypeError(type(pol))
