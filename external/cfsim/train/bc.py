"""Behaviour cloning of the expert: 19 -> 128 -> 128 -> 4 MLP (torch), exported to a numpy-only ``.npz``.

    .venv/bin/python -m train.bc --data models/fly/data/data_r0.npz --out models/fly/round0.npz --epochs 30 [--obs-version 2]

(``--epochs 30`` is what train/dagger.py uses; the CLI default 12 does NOT reproduce round0.npz.)
The export carries ``metadata_json`` (plan-fixes.md "Shared interface", see runtime/mlp.py), built from the data
files' meta (env firmware / cmd_hz / drones_on_dongle and the measured telemetry sample age).

Recipe (after skysim/bc_policy.py): input normalisation (train mean/std, stored in the export), tanh hidden layers,
output a = clip(1.05 tanh(z), -1, 1) in the normalised action space of runtime/obs.py (1.05 margin so the expert's
saturated commands - roll/pitch +-20 deg, thrust cap 60000 - are reachable with finite pre-activations), loss =
per-action MSE divided by that action's label variance (std floored at 0.1 normalised units, so the nearly
constant yawrate label (std 0.02) does not dominate), AdamW + cosine LR decay,
validation on held-out EPISODES.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runtime.expert import DEFAULT_GAINS  # noqa: E402
from runtime.mlp import weights_hash  # noqa: E402
from runtime.obs import ACTION_OFFSET, ACTION_SCALE, OBS_VERSIONS, action_to_norm, obs_dim  # noqa: E402

HIDDEN = (128, 128)
OUT_MARGIN = 0.05


def pick_device(pref="auto"):
    import torch
    if pref != "auto":
        return torch.device(pref)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_model(hidden=HIDDEN, activation="tanh", obs_version=1):
    from torch import nn
    dims = (obs_dim(obs_version),) + tuple(hidden)
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.Tanh() if activation == "tanh" else nn.ReLU()]
    layers.append(nn.Linear(dims[-1], 4))
    return nn.Sequential(*layers)


def split_episodes(episode: np.ndarray, val_frac: float, seed: int):
    ids = np.unique(episode)
    rng = np.random.default_rng(seed)
    val_ids = rng.choice(ids, max(1, int(round(val_frac * ids.size))), replace=False)
    va = np.isin(episode, val_ids)
    return ~va, va


def train(obs, label, episode, epochs=12, batch=8192, lr=3e-3, lr_min=5e-5, weight_decay=0.0, val_frac=0.05,
          seed=0, device="auto", activation="tanh", hidden=HIDDEN, verbose=True, max_rows=None, obs_version=1,
          init: dict | None = None):
    """obs (M, obs_dim(obs_version)) features, label (M, 4) cflib units. Returns (export dict, info).
    ``init`` (MLP #2 warm start, plan-track.md; default None = the unchanged MLP #1 recipe): an exported parameter
    dict (``W0 b0 ...``, ``obs_mean``, ``obs_std``, e.g. ``runtime.mlp.warm_start_v3``) whose weights initialise the
    network and whose obs_mean/obs_std are used instead of the data statistics; its validation MSE before training is
    reported as ``val_mse_init``."""
    if obs.shape[1] != obs_dim(obs_version):
        raise ValueError(f"obs has {obs.shape[1]} columns, obs v{obs_version} needs {obs_dim(obs_version)}")
    import torch
    torch.manual_seed(seed)
    dev = pick_device(device)
    y = action_to_norm(label).astype(np.float32)
    y = np.clip(y, -1.0, 1.0)
    tr, va = split_episodes(episode, val_frac, seed)
    x_tr, y_tr = obs[tr], y[tr]
    if max_rows is not None and x_tr.shape[0] > max_rows:
        sel = np.random.default_rng(seed).choice(x_tr.shape[0], max_rows, replace=False)
        x_tr, y_tr = x_tr[sel], y_tr[sel]
    x_va, y_va = obs[va], y[va]
    if init is None:
        mean = x_tr.mean(0, dtype=np.float64).astype(np.float32)
        std = np.maximum(x_tr.std(0, dtype=np.float64), 1e-3).astype(np.float32)
    else:
        mean = np.asarray(init["obs_mean"], np.float32).copy()
        std = np.asarray(init["obs_std"], np.float32).copy()
    var_w = 1.0 / np.maximum(y_tr.std(0, dtype=np.float64), 0.1) ** 2      # std floor 0.1 (yawrate std ~0.02)
    var_w = (var_w / var_w.mean()).astype(np.float32)
    model = build_model(hidden, activation, obs_version)
    if init is not None:
        lin0 = [m for m in model if hasattr(m, "weight")]
        with torch.no_grad():
            for i, m in enumerate(lin0):
                m.weight.copy_(torch.as_tensor(np.asarray(init[f"W{i}"], np.float32).T))
                m.bias.copy_(torch.as_tensor(np.asarray(init[f"b{i}"], np.float32)))
    model = model.to(dev)
    Xt = torch.as_tensor((x_tr - mean) / std, device=dev)
    Yt = torch.as_tensor(y_tr, device=dev)
    Xv = torch.as_tensor((x_va - mean) / std, device=dev)
    Yv = torch.as_tensor(y_va, device=dev)
    W = torch.as_tensor(var_w, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = Xt.shape[0]
    spe = max(1, n // batch)
    total = epochs * spe
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=lr_min)
    g = torch.Generator(device="cpu").manual_seed(seed)

    def fwd(x):
        return torch.clamp((1.0 + OUT_MARGIN) * torch.tanh(model(x)), -1.0, 1.0)

    def val_loss():
        model.eval()
        with torch.no_grad():
            se = torch.zeros(4, device=dev)
            for i in range(0, Xv.shape[0], 65536):
                se += ((fwd(Xv[i:i + 65536]) - Yv[i:i + 65536]) ** 2).sum(0)
        model.train()
        mse = (se / max(1, Xv.shape[0])).cpu().numpy()
        return mse
    hist = []
    mse_init = val_loss().tolist() if init is not None else None
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        for k in range(spe):
            idx = perm[k * batch:(k + 1) * batch]
            loss = (((fwd(Xt[idx]) - Yt[idx]) ** 2) * W).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        mse = val_loss()
        hist.append({"epoch": ep + 1, "val_mse_norm": mse.tolist(), "val_wmse": float((mse * var_w).mean()),
                     "time_s": time.time() - t0})
        if verbose:
            print(f"  epoch {ep + 1}/{epochs} val mse (norm units) {np.round(mse, 5).tolist()} "
                  f"weighted {hist[-1]['val_wmse']:.5f} [{time.time() - t0:.0f} s]", flush=True)
    model = model.cpu()
    lin = [m for m in model if hasattr(m, "weight")]
    ex = {}
    for i, m in enumerate(lin):
        ex[f"W{i}"] = m.weight.detach().numpy().T.astype(np.float32).copy()
        ex[f"b{i}"] = m.bias.detach().numpy().astype(np.float32).copy()
    ex.update(obs_mean=mean, obs_std=std, act_scale=ACTION_SCALE.astype(np.float64),
              act_offset=ACTION_OFFSET.astype(np.float64), out_margin=np.float64(OUT_MARGIN),
              activation=np.array(activation), obs_spec_version=np.int64(obs_version),
              obs_dim=np.int64(obs_dim(obs_version)), features=np.array(OBS_VERSIONS[obs_version]))
    info = {"rows_train": int(x_tr.shape[0]), "rows_val": int(x_va.shape[0]), "epochs": epochs, "batch": batch,
            "lr": lr, "device": str(dev), "history": hist, "val_mse_norm": hist[-1]["val_mse_norm"],
            "label_std_norm": y_tr.std(0).tolist(), "hidden": list(hidden), "activation": activation,
            "obs_version": obs_version}
    if init is not None:
        info["val_mse_init"] = mse_init
        info["init"] = "warm start (init params)"
    return ex, info


def make_metadata(ex: dict, data_info: dict, trained: str | None = None, expert_gains: dict | None = None) -> dict:
    """The deploy contract (plan-fixes.md "Shared interface"). ``data_info`` from ``load_data(..., info=True)``."""
    import datetime
    ver = int(np.asarray(ex["obs_spec_version"]))
    g = DEFAULT_GAINS if expert_gains is None else expert_gains
    env = data_info["env"]
    return {"obs_version": f"v{ver}", "firmware": env["firmware"], "cmd_hz": int(env["cmd_hz"]),
            "drones_on_dongle": int(env["drones_on_dongle"]),
            "train_sample_age_ms": {"p50": round(data_info["sample_age_ms"]["p50"], 3),
                                    "p95": round(data_info["sample_age_ms"]["p95"], 3)},
            "trained": trained or datetime.date.today().isoformat(), "git_free_hash": weights_hash(ex),
            "obs_dim": obs_dim(ver), "features": list(OBS_VERSIONS[ver]),
            "expert_gains": {k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()}}


def export(path: str, ex: dict, meta: dict, metadata: dict | None = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    extra = {} if metadata is None else {"metadata_json": np.array(json.dumps(metadata))}
    np.savez(path, **ex, meta=np.array(json.dumps(meta)), **extra)


def load_data(paths, obs_version: int = 1, info: bool = False):
    """Concatenate data files -> obs (v1: 19 features; v2: + the 4 expert integral terms), labels, episode ids.
    ``info=True`` also returns {sample_age_ms (row-weighted p50/p95 of the files), env} from the files' meta."""
    off = 0
    obs, lab, epi, ages, envs = [], [], [], [], []
    for p in paths:
        with np.load(p) as d:
            o = d["obs"]
            if obs_version == 2:
                if "integ" not in d.files:
                    raise ValueError(f"{p} has no 'integ' (collected before obs v2); re-collect it")
                o = np.concatenate([o, d["integ"]], axis=1)
            obs.append(o)
            lab.append(d["label"])
            epi.append(d["episode"] + off)
            off += int(d["episode"].max()) + 1
            m = json.loads(str(d["meta"]))
        if m.get("sample_age_ms"):
            ages.append((m["sample_age_ms"], o.shape[0]))
        if m.get("env"):
            envs.append(m["env"])
    out = (np.concatenate(obs), np.concatenate(lab), np.concatenate(epi))
    if not info:
        return out
    if any(e != envs[0] for e in envs):
        raise ValueError(f"data files come from different env settings: {envs}")
    w = np.array([n for _, n in ages], float)
    age = {q: float(np.average([a[q] for a, _ in ages], weights=w)) for q in ("p50", "p95")} if ages else None
    return out + ({"sample_age_ms": age, "env": envs[0] if envs else None},)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["models/fly/data_r0.npz"])
    ap.add_argument("--out", default="models/fly/round0.npz")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obs-version", type=int, default=1, choices=sorted(OBS_VERSIONS))
    a = ap.parse_args()
    obs, lab, epi, dinfo = load_data(a.data, a.obs_version, info=True)
    ex, info = train(obs, lab, epi, epochs=a.epochs, batch=a.batch, lr=a.lr, device=a.device, seed=a.seed,
                     obs_version=a.obs_version)
    md = make_metadata(ex, dinfo) if dinfo["env"] and dinfo["sample_age_ms"] else None
    if md is None:
        print("WARNING: data files have no env / sample-age meta (collected before 2026-12-04): no metadata_json")
    export(a.out, ex, {"data": a.data, **info}, md)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
