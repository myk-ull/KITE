"""Top view + height / error over time of one flight -> <flight>/topview.png.

    .venv/bin/python -m tools.flight_plot flights/20261205-142859_ui_student
    .venv/bin/python -m tools.flight_plot --all            # every flight in flights/ that has samples

Everything is the drone's own ESTIMATE (takeoff frame: x forward, y left, metres); there is no ground truth.
Top view: the marker path (dashed), the drone's track coloured by its distance to the marker (policy phase),
takeoff (orange) and landing (red). Below: height and marker distance over time, phases shaded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PHASES = ("idle", "hl_takeoff", "policy", "hold_level", "hl_land", "stopped", "estopped", "landed", "lost")
TAKEOFF, POLICY, LAND = 1, 2, 4
PHASE_COL = {1: "#e8a33d", 2: "#4ea1ff", 3: "#ffd166", 4: "#d9534f"}


def policy_name(meta) -> str:
    p = meta.get("policy")
    p = p if isinstance(p, str) else (p or {}).get("path") or ""
    if "track/student" in p:
        return "MLP #2"
    if "fly/student" in p:
        return "MLP #1"
    if "Tracking" in p:
        return "tracking expert"
    if "Position" in p or p == "expert":
        return "position expert"
    return Path(p).stem or "?"


def plot(folder: Path, out_name="topview.png") -> str | None:
    z = np.load(folder / "flight.npz")
    meta = json.loads((folder / "meta.json").read_text())
    if "log" not in z.files or z["t"].size < 10:
        return None
    t = z["t"] - z["t"][0]
    L = z["log"][:, 0, :]
    ph = z["phase"][:, 0] if "phase" in z.files else np.full(len(t), POLICY)
    tg = z["target"][:, 0, :] if "target" in z.files else np.full((len(t), 3), np.nan)
    on = (ph == POLICY) & np.isfinite(tg).all(1) & np.isfinite(L[:, :2]).all(1)
    err = np.full(len(t), np.nan)
    err[on] = np.linalg.norm(L[on, :2] - tg[on, :2], axis=1)
    moving = np.r_[0, np.linalg.norm(np.diff(tg[:, :3], axis=0), axis=1)] > 1e-6
    vt = np.nanmax(np.linalg.norm(z["target_vel"][:, 0, :], axis=1)) if "target_vel" in z.files and on.any() else 0.0

    fig = plt.figure(figsize=(8.5, 9.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.25], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    if on.any():
        ax.plot(tg[on, 1], tg[on, 0], "--", c="#888", lw=1.2, label="marker", zorder=1)
        ax.scatter(tg[on & ~moving, 1][:1], tg[on & ~moving, 0][:1], marker="+", c="#3ddc84", s=80, zorder=2)
        sc = ax.scatter(L[on, 1], L[on, 0], c=err[on] * 100, s=4, cmap="viridis", zorder=3,
                        vmin=0, vmax=max(5.0, np.nanpercentile(err[on] * 100, 99)), label="drone (estimate)")
        fig.colorbar(sc, ax=ax, label="distance to marker (cm)", shrink=0.8)
    for p, lab in ((TAKEOFF, "takeoff"), (LAND, "landing")):
        k = ph == p
        if k.any():
            ax.plot(L[k, 1], L[k, 0], c=PHASE_COL[p], lw=1.2, label=lab, zorder=4)
    after = ph > LAND
    if after.any():
        ax.plot(L[after, 1], L[after, 0], c=PHASE_COL[LAND], lw=1.2, zorder=4)
    ax.plot([0], [0], "x", c="#e0b400", ms=10, mew=2, label="takeoff mark", zorder=5)
    end = np.flatnonzero(np.isfinite(L[:, 0]))[-1]
    ax.plot(L[end, 1], L[end, 0], "o", mfc="none", mec="#d9534f", ms=9, mew=1.5, label="end (estimate)", zorder=5)
    ax.invert_xaxis()
    ax.set_xlabel("y (m, left +)")
    ax.set_ylabel("x (m, forward +)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="best")

    stats = ""
    if on.any():
        e = err[on] * 100
        stats = f"  ·  distance to marker median {np.median(e):.1f} cm, p90 {np.percentile(e, 90):.1f}, max {e.max():.1f}"
    events = [e for e in meta.get("events", []) if e.get("action") not in (None, "none", "policy", "hl_takeoff")]
    alarm = next((f"{e['action']}: {e['reason']}" for e in events if e.get("kind") not in ("info", None)), None)
    ax.set_title(f"{folder.name}  ·  {policy_name(meta)}  ·  marker speed ≤ {vt:.2f} m/s\n"
                 f"{'OK' if meta.get('ok') else 'NOT OK'}{stats}" + (f"\n{alarm[:110]}" if alarm else ""),
                 fontsize=9)

    bx = fig.add_subplot(gs[1])
    bx.plot(t, L[:, 2], c="#333", lw=1.2, label="height (m)")
    if on.any():
        bx.plot(t[on], tg[on, 2], "--", c="#888", lw=1, label="marker height")
    for p, c in PHASE_COL.items():
        k = ph == p
        if k.any():
            bx.axvspan(t[k][0], t[k][-1], color=c, alpha=0.12, lw=0)
    bx.set_xlabel("time since takeoff command (s)")
    bx.set_ylabel("height (m)")
    bx.grid(alpha=0.25)
    if on.any():
        cx = bx.twinx()
        cx.plot(t, err * 100, c="#4ea1ff", lw=0.9, label="distance to marker (cm)")
        cx.set_ylabel("distance to marker (cm)", color="#4ea1ff")
        cx.set_ylim(bottom=0)
    bx.legend(fontsize=7, loc="upper left")
    bx.set_title("shaded: orange takeoff · blue policy · red landing  (all positions are the drone's own estimate)",
                 fontsize=8, color="#666")
    out = folder / out_name
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flights", nargs="*", help="flight folders")
    ap.add_argument("--all", action="store_true", help="every folder in flights/")
    a = ap.parse_args(argv)
    folders = sorted(Path("flights").glob("2*/")) if a.all else [Path(f) for f in a.flights]
    if not folders:
        ap.error("give flight folders or --all")
    for f in folders:
        try:
            r = plot(f)
            print(f"{f.name}: {r or 'no samples, skipped'}")
        except Exception as e:
            print(f"{f.name}: FAILED {type(e).__name__}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
