"""Two-drone replay of a synced stage run (airleague real/live/stage.py) for viz/replay.html.

    .venv/bin/python -m viz.stage_replay --cf flights/<stage run> --tello <tello log>.stage.json [--name NAME]

Room frame (origin at the floor centre, x / y on the floor, z up, metres), one clock: t = 0 at GO, the instant both
game paths start. Crazyflie: in a sim run the cfsim twin's TRUE position and attitude (sim_truth.npy), else its own
estimate from flight.npz; its marker and the path it was given. Tello: the stand-in's true position in a sim run,
else the player's plan position (dead-reckoned when its speed scales are set): the Tello has no absolute position.
stage.py runs this itself at the end of a run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deploy.runner import PHASES

OUT = Path(__file__).with_name("replays")
POLICY = PHASES.index("policy")
HZ = 100


def _interp(tq, t, X):
    """Linear interpolation per column, NaN outside [t0, t1]."""
    out = np.column_stack([np.interp(tq, t, X[:, k]) for k in range(X.shape[1])])
    out[(tq < t[0]) | (tq > t[-1])] = np.nan
    return out


def build(cf_dir: Path, tello_json: Path, name: str | None = None) -> str:
    z = np.load(cf_dir / "flight.npz")
    meta = json.loads((cf_dir / "meta.json").read_text())
    st = json.loads((cf_dir / "stage.json").read_text())
    tl = json.loads(Path(tello_json).read_text())
    game = json.loads((Path(st["game"]) / "game.json").read_text())
    go = st["go_wall"] if st["go_wall"] is not None else tl["go_wall"]
    if go is None or st["clock_pair"] is None:
        raise SystemExit("this run never reached GO: nothing to line up")
    mark = np.asarray(st["mark"], float)

    t, ph = z["t"], z["phase"][:, 0]
    t0 = t[np.flatnonzero(ph == POLICY)[0]]
    wall_c, tpol_c = st["clock_pair"]
    to_rel = lambda tr: wall_c + (tr - t0 - tpol_c) - go          # noqa: E731  runner clock -> s from GO
    tc = to_rel(t)
    est = z["log"][:, 0, :3] + mark
    att = z["log"][:, 0, 6:9]
    tg = z["target"][:, 0, :3] + mark

    truth_f = cf_dir / "sim_truth.npy"
    if truth_f.exists():
        R = np.load(truth_f)
        tt, pos, rpy, mot = R[:, 0] - go, R[:, 1:4] + mark, R[:, 4:7], R[:, 7]
        cf_src = "cfsim twin truth"
    else:
        tt, pos, rpy, mot = tc, est, att, (ph > 0).astype(float)
        cf_src = "Crazyflie's own estimate"

    tr = np.asarray(tl["trace"], float)
    te, tp, tfly = tr[:, 0] - go, tr[:, 1:4], tr[:, 4]
    flying_t = np.concatenate([tt[mot > 0.5], te[tfly > 0.5]])
    T = np.arange(flying_t.min() - 0.5, flying_t.max() + 1.0, 1.0 / HZ)

    P = _interp(T, tt, pos)
    A = _interp(T, tt, rpy)
    M = np.interp(T, tt, mot, left=0, right=0)
    E = _interp(T, tc, est)
    phase = ph[np.clip(np.searchsorted(tc, T, side="right") - 1, 0, len(ph) - 1)].astype(int)
    phase[(T < tc[0]) | (T > tc[-1])] = 0
    k = np.clip(np.searchsorted(tc, T, side="right") - 1, 0, len(tc) - 1)
    MK = np.where(((phase == POLICY) & (T >= tc[0]))[:, None], tg[k], np.nan)
    TP = _interp(T, te, tp)
    TP[np.interp(T, te, tfly, left=0, right=0) < 0.5] = np.nan
    TP[np.isnan(TP).any(1) & (T > te[0]) & (T < te[-1])] = np.nan
    on_ground = np.interp(T, te, tfly, left=0, right=0) < 0.5            # show the Tello on its mark when landed
    first = tp[0] if len(tp) else np.zeros(3)
    TP[on_ground & (T < 0)] = [first[0], first[1], 0.0]
    last = tp[-1] if len(tp) else np.zeros(3)
    TP[on_ground & (T >= 0)] = [last[0], last[1], 0.0]

    after_go = (tc >= 0) & (ph == POLICY)
    cf_path = tg[after_go][::5]
    plan = np.asarray(tl["plan"], float)
    d = np.linalg.norm(P - TP, axis=1)
    ok = np.isfinite(d) & (M > 0.5)

    r3 = lambda a: [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in a]  # noqa: E731
    nm = name or f"stage_{Path(st['game']).name}_{cf_dir.name.split('_')[0]}{'_sim' if st['sim'] else ''}"
    evs = [{"t": round(float(to_rel(e["t"])), 3), "action": e.get("action"), "reason": e.get("reason")}
           for e in meta["events"] if e.get("action") not in (None, "none")]
    evs.append({"t": 0.0, "action": "GO", "reason": "both game paths start"})
    out = {
        "name": nm, "source": f"{cf_dir} + {tello_json}", "policy": str(meta.get("policy", {}).get("path", "")
                                                                         if isinstance(meta.get("policy"), dict) else meta.get("policy")),
        "seed": 0, "hz": HZ,
        "frame": f"room frame, t = 0 at GO; Crazyflie: {cf_src}; Tello: {tl['source']}",
        "room": meta["room"], "phases": list(PHASES),
        "path": r3(cf_path), "t": [round(float(v), 3) for v in T],
        "pos": r3(P), "rpy": r3(A), "est": r3(E), "motors": [int(v > 0.5) for v in M], "phase": [int(v) for v in phase],
        "marker": r3(MK), "real_est": [None] * len(T),
        "marks": [game["tello_takeoff_mark_room_m"], game["crazyflie_takeoff_mark_room_m"]],
        "others": [{"name": "Tello", "kind": "tello", "pos": r3(TP), "path": r3(plan[:, 1:4])}],
        "closest_m": round(float(d[ok].min()), 3) if ok.any() else None,
        "events": sorted(evs, key=lambda e: e["t"]),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / f"{nm}.json").write_text(json.dumps(out, separators=(",", ":")))
    idx = sorted(p.stem for p in OUT.glob("*.json") if p.name != "index.json")
    (OUT / "index.json").write_text(json.dumps(idx))
    print(f"replay {nm}: {T[0]:.1f} to {T[-1]:.1f} s from GO, closest {out['closest_m']} m -> {OUT / (nm + '.json')}")
    return nm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cf", required=True, type=Path)
    ap.add_argument("--tello", required=True, type=Path)
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    build(a.cf, a.tello, a.name)


if __name__ == "__main__":
    main()
