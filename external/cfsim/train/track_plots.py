"""Plots for docs/track.md from models/track/eval/results.json (+ one example flight).

    .venv/bin/python -m train.track_plots
-> docs/plots/track_learning_curves.png, docs/plots/track_per_type.png, docs/plots/track_example.png
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

C = {"mlp2": "#2a78d6", "mlp2_scratch": "#eb6834", "mlp1": "#1baf7a", "teacher": "#52514e", "marker": "#0b0b0b"}
LABEL = {"mlp2": "MLP #2 (warm start)", "mlp2_scratch": "MLP #2 (from scratch)", "mlp1": "MLP #1",
         "teacher": "teacher"}
OUT = "docs/plots"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4ae")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def learning_curves(res, plt):
    lc = res["learning_curves"]
    wc = json.load(open("models/track/warmstart_curve.json")) if os.path.exists("models/track/warmstart_curve.json") \
        else None
    fig, axes = plt.subplots(1, 2 if wc else 1, figsize=(10.5 if wc else 6.0, 4.0), dpi=150, squeeze=False)
    ax = axes[0, 0]
    for name, key in (("warm", "mlp2"), ("scratch", "mlp2_scratch")):
        rr = lc[name]["rounds"]
        ax.plot([r["round"] for r in rr], [100 * r["val_err_est"] for r in rr], "-o", color=C[key], lw=2, ms=6,
                label=LABEL[key], clip_on=False)
    t = 100 * lc["warm"]["teacher_val"]
    ax.axhline(t, color=C["teacher"], lw=1.5, ls="--", label=f"teacher ({t:.1f} cm)")
    ax.set_xlabel("round (-1 = warm start untrained, = MLP #1 for still markers only; 0 = BC; 1-5 = DAgger)", fontsize=8, color="#52514e")
    ax.set_ylabel("validation tracking error, cm (estimate)", fontsize=9, color="#52514e")
    ax.set_xticks(range(-1, 6))
    ax.set_ylim(0, None)
    ax.set_title("Main runs (8192 teacher episodes)", fontsize=10, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    if wc:
        ax = axes[0, 1]
        for init, key in (("warm", "mlp2"), ("scratch", "mlp2_scratch")):
            rr = [r for r in wc["runs"] if r["init"] == init]
            ax.plot([r["episodes"] for r in rr], [100 * r["val_err_est"] for r in rr], "-o", color=C[key], lw=2, ms=6,
                    label=LABEL[key])
        ax.axhline(t, color=C["teacher"], lw=1.5, ls="--", label="teacher")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("teacher episodes used for BC (no DAgger)", fontsize=9, color="#52514e")
        ax.set_ylabel("validation tracking error, cm", fontsize=9, color="#52514e")
        ax.set_title("Diagnostic: little teacher data", fontsize=10, loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "track_learning_curves.png"))
    plt.close(fig)


def per_type(res, plt):
    full = res["moving"]["full"]
    types = ["line", "circle8", "wander", "replay"]
    names = ["teacher", "mlp2", "mlp2_scratch", "mlp1"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    w = 0.2
    for j, n in enumerate(names):
        y = [100 * full[n]["track"]["per_type"][t]["err_est_mean_m"] for t in types]
        ax.bar(np.arange(4) + (j - 1.5) * w, y, w * 0.92, color=C[n], label=LABEL[n])
    ax.axhline(10, color="#e34948", lw=1, ls=":")
    ax.text(3.55, 10.2, "10 cm bar", fontsize=8, color="#52514e", ha="right", va="bottom")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["straight runs", "circles / figure-8s", "wander", "MLP #1 replays"], fontsize=9)
    ax.set_ylabel("mean tracking error, cm (estimate)", fontsize=9, color="#52514e")
    ax.set_title("Test episodes: tracking error per path type", fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_ylim(0, max(13, ax.get_ylim()[1]))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "track_per_type.png"))
    plt.close(fig)


def example(plt):
    from runtime.mlp import MLPPolicy
    from train import track_bank
    from train.track_rollout import rollout_track
    bank = track_bank.load("test")
    n, seed = 64, 930001
    trajs = {}
    for name, path in (("mlp1", "models/fly/student.npz"), ("mlp2", "models/track/student.npz")):
        r = rollout_track(n, seed, policy=MLPPolicy.load(path, n), record=False, bank=bank,
                          task_kwargs={"types": (2,), "air_frac": 1.0}, keep_traj=True)
        trajs[name] = r["traj"]
    mk = trajs["mlp2"]["marker"]
    sp = np.linalg.norm(np.diff(mk, axis=1), axis=2) * 100.0
    e1 = np.linalg.norm(trajs["mlp1"]["est"] - mk, axis=2)
    i = int(np.argmax(np.where(sp.max(1) > 0.4, e1[:, 200:].mean(1), -1)))   # a fast episode, MLP #1's worst
    t = np.arange(1, mk.shape[1] + 1) / 100.0
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150, gridspec_kw={"width_ratios": [1, 1.4]})
    ax.plot(mk[i, :, 0], mk[i, :, 1], color=C["marker"], lw=1.2, ls="--", label="marker")
    for name in ("mlp1", "mlp2"):
        e = trajs[name]["est"][i]
        ax.plot(e[:, 0], e[:, 1], color=C[name], lw=1.8, label=LABEL[name])
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x, m (takeoff frame)", fontsize=9, color="#52514e")
    ax.set_ylabel("y, m", fontsize=9, color="#52514e")
    ax.set_title("Top view (drone estimate)", fontsize=10, loc="left")
    _style(ax)
    ax.grid(color="#e6e5e0", linewidth=0.8)
    for name in ("mlp1", "mlp2"):
        err = np.linalg.norm(trajs[name]["est"][i] - mk[i], axis=1)
        bx.plot(t, 100 * err, color=C[name], lw=1.8, label=LABEL[name])
    bx.axvspan(0, 2, color="#e6e5e0", lw=0)
    bx.text(1.0, bx.get_ylim()[1] * 0.95, "catch-up\n(not scored)", fontsize=8, color="#52514e", ha="center", va="top")
    bx.set_xlabel("time, s", fontsize=9, color="#52514e")
    bx.set_ylabel("distance to marker, cm (estimate)", fontsize=9, color="#52514e")
    bx.set_title(f"Tracking error over the episode (marker up to {sp[i].max():.2f} m/s)", fontsize=10, loc="left")
    _style(bx)
    bx.legend(frameon=False, fontsize=8, loc="center right")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "track_example.png"))
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.load(open("models/track/eval/results.json"))
    os.makedirs(OUT, exist_ok=True)
    learning_curves(res, plt)
    per_type(res, plt)
    example(plt)
    print("wrote docs/plots/track_learning_curves.png, track_per_type.png, track_example.png")


if __name__ == "__main__":
    main()
