"""Summarize the recorded December 5 single-quad flights from a local git ref."""

import argparse
import io
import json
import subprocess
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = "real/logs/2026-12-05"
LOG_REVISION = "ea04570fc35299f91a3c3776e5d975977246143e"
FIGURE_EIGHT = "20261205-142859_ui_student"
UPDOWN = "20261205-133013_updown_1m_mlp2"
OUTPUT = ROOT / "quadcopter/reports/sim2real_recorded_flights.png"
TARGET_COLOR = "#475569"
ESTIMATE_COLOR = "#036a7c"


def read_flight(revision, name):
    path = f"{revision}:{LOG_DIR}/{name}"
    meta = json.loads(subprocess.check_output(["git", "show", f"{path}/meta.json"], cwd=ROOT))
    data = subprocess.check_output(["git", "show", f"{path}/flight.npz"], cwd=ROOT)
    with np.load(io.BytesIO(data), allow_pickle=False) as flight:
        policy = flight["phase"][:, 0] == meta["phases"].index("policy")
        time = flight["t"] - flight["t"][0]
        estimate = flight["log"][:, 0, :6]
        target = np.column_stack((flight["target"][:, 0], flight["target_vel"][:, 0]))
    if not np.any(policy) or not np.isfinite(estimate[policy]).all() or not np.isfinite(target[policy]).all():
        raise ValueError(f"Missing policy-phase data in {name}")
    return time, estimate, target, policy


def print_tracking(label, estimate, target, mask):
    error = estimate[mask] - target[mask]
    position_error = np.linalg.norm(error[:, :3], axis=1)
    velocity_error = np.linalg.norm(error[:, 3:], axis=1)
    median, p90, peak = np.quantile(position_error, [0.5, 0.9, 1.0])
    print(
        f"{label} ({len(error)} ticks) | position RMS {np.sqrt(np.mean(position_error**2)):.4f} m, "
        f"median {median:.4f} m, p90 {p90:.4f} m, max {peak:.4f} m | "
        f"velocity RMS {np.sqrt(np.mean(velocity_error**2)):.4f} m/s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default=LOG_REVISION, help="Local git revision containing the recordings")
    args = parser.parse_args()

    _, fig_estimate, fig_target, fig_policy = read_flight(args.ref, FIGURE_EIGHT)
    moving = fig_policy & (np.linalg.norm(fig_target[:, 3:], axis=1) > 0)
    up_time, up_estimate, up_target, up_policy = read_flight(args.ref, UPDOWN)
    print_tracking("Figure-8, entire policy phase", fig_estimate, fig_target, fig_policy)
    print_tracking("Figure-8, moving target", fig_estimate, fig_target, moving)
    print_tracking("Up/down, hover only", up_estimate, up_target, up_policy)
    print(f"Up/down hover height range {up_estimate[up_policy, 2].min():.3f}–{up_estimate[up_policy, 2].max():.3f} m")
    for label, path in (("Estimate", fig_estimate[moving]), ("Target", fig_target[moving])):
        span_x, span_y = np.ptp(path[:, :2], axis=0)
        print(f"Figure-8 {label.lower()} x/y span {span_x:.3f} × {span_y:.3f} m")

    figure, (top, height) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    top.plot(*fig_estimate[moving, :2].T, color=ESTIMATE_COLOR, lw=1.5, label="Onboard estimate")
    top.plot(*fig_target[moving, :2].T, "--", color=TARGET_COLOR, lw=1.5, label="Logged target")
    top.set(title="Figure-8 · moving segment", xlabel="Room x (m)", ylabel="Room y (m)", aspect="equal")

    height.plot(up_time, up_estimate[:, 2], color=ESTIMATE_COLOR, lw=1.5, label="Onboard estimate")
    height.plot(up_time[up_policy], up_target[up_policy, 2], "--", color=TARGET_COLOR, lw=1.5, label="Logged target")
    start, end = up_time[up_policy][[0, -1]]
    height.axvspan(start, end, color=ESTIMATE_COLOR, alpha=0.08, label="Policy hover")
    height.set(title="Up/down · full recording", xlabel="Time since first sample (s)", ylabel="Room z (m)")

    for axes in (top, height):
        axes.set_axisbelow(True)
        axes.grid(color="#e2e8f0")
        axes.spines[["top", "right"]].set_visible(False)
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    height.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=3, frameon=False)
    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
