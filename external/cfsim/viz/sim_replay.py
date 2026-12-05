"""Sim twin of a real flight, saved as a replay for viz/replay.html (free camera, for overlaying on a video).

    .venv/bin/python -m viz.sim_replay flights/20261205-142859_ui_student            # -> viz/replays/<name>.json
    .venv/bin/python -m viz.sim_replay flights/<real flight> --seed 3 --name fig8_take2

The sim flies the SAME marker the real drone chased: the real log's target position + velocity, replayed against
the policy-phase clock, through the same deploy runner, policy, takeoff / landing profile and fence (read from the
real flight's meta.json). The sim's handover therefore comes the same 2.8 s after its takeoff command, the path
starts at the same moment, and the landing is requested at the same time. t = 0 in the replay is the HL takeoff
command in both the sim and the real log, so the replay lines up with a video at liftoff.

Saved per 100 Hz frame (takeoff frame: x forward, y left, z up, metres): sim truth position + roll / pitch / yaw
[deg], the sim drone's own estimate, motors on, phase; the marker; and the REAL drone's estimate from the log.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deploy.fly import load_policy
from deploy.runner import FlightRunner, PHASES
from deploy.safety import KillSwitch, RoomConfig
from deploy.sim_link import SimWorld

OUT = Path(__file__).with_name("replays")
POLICY = PHASES.index("policy")


def marker_from_log(z):
    """(t_policy (K,), target6 (K, 6)) from a flight.npz: the marker the policy saw, on the policy-phase clock."""
    t, ph = z["t"], z["phase"][:, 0]
    tg = z["target"][:, 0, :]
    tv = z["target_vel"][:, 0, :] if "target_vel" in z.files else np.zeros_like(tg)
    k = (ph == POLICY) & np.isfinite(tg).all(1)
    if not k.any():
        raise SystemExit("this flight has no policy phase with a target: nothing to replay")
    t0 = t[np.flatnonzero(ph == POLICY)[0]]
    return t[k] - t0, np.column_stack([tg[k], np.nan_to_num(tv[k])]), t - t[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight", help="a real (or sim) flight folder with flight.npz + meta.json")
    ap.add_argument("--policy", default=None, help="default: the policy of the real flight")
    ap.add_argument("--seed", type=int, default=0, help="sim physics / sensor-noise draw")
    ap.add_argument("--name", default=None, help="replay name (default: the flight folder name)")
    a = ap.parse_args(argv)

    src = Path(a.flight)
    z = np.load(src / "flight.npz")
    meta = json.loads((src / "meta.json").read_text())
    tp, tgt6, t_real = marker_from_log(z)
    pol = meta.get("policy")
    pol_path = a.policy or (pol if isinstance(pol, str) else (pol or {}).get("path"))
    if not pol_path or "expert" in str(pol_path).lower():
        pol_path = "expert"

    def marker(t_policy, logs=None):
        i = np.searchsorted(tp, t_policy, side="right") - 1
        return tgt6[min(max(i, 0), len(tp) - 1)][None, :].copy()

    rm = meta["room"]
    room = RoomConfig(x=tuple(rm["x"]), y=tuple(rm["y"]), height=rm["height"], margin_xy=rm.get("margin_xy", 0.5))
    world = SimWorld(n_drones=1, seed=a.seed, pacing="fast", cmd_hz=int(round(meta.get("rate_hz", 100))),
                     env_kwargs={"room": {"size_x": 6.0, "size_y": 6.0, "height": 5.0}})   # 5 m tall sim room
    rec = []
    step0 = world._step

    def step_and_record():                     # one row per 10 ms sim step, straight from the physics
        step0()
        tr = world.truth()
        rec.append((world.t, *tr["pos_takeoff"][0], *np.degrees(tr["rpy"][0]), *tr["est_pos"][0],
                    float(tr["motors_on"][0])))
    world._step = step_and_record

    policy = load_policy(pol_path, 1, meta.get("rate_hz", 100.0))
    runner = FlightRunner(
        world.links, policy, marker, rate_hz=meta.get("rate_hz", 100.0), room=room, takeoff_xy=world.takeoff_xy(),
        clock=world.clock, name="replay_" + src.name, out_dir=str(OUT / "_runs"), takeoff="hl",
        takeoff_height=meta.get("takeoff_height", 0.9), takeoff_duration=meta.get("takeoff_duration", 1.8),
        land_duration=meta.get("land_duration"), land_cutoff=meta.get("land_cutoff"),
        flight_time_s=float(tp[-1]) + 0.01, fallback=None, kill_switch=KillSwitch(), verbose=False,
        metadata={"replay_of": str(src)})
    res = runner.run()
    t_hl = next(e["t"] for e in res.events if e.get("action") == "hl_takeoff")

    R = np.array(rec)
    R = R[(R[:, 0] >= t_hl - 1.0)]
    simz = np.load(Path(res.dir) / "flight.npz")
    sim_phase_t = simz["t"]
    sim_phase = simz["phase"][:, 0]
    ph_idx = np.clip(np.searchsorted(sim_phase_t, R[:, 0], side="right") - 1, 0, len(sim_phase) - 1)
    phase = np.where(R[:, 0] < sim_phase_t[0], 0, sim_phase[ph_idx])

    # marker on the replay clock: sim policy start (= sim takeoff + handover delay) + t_policy
    t_pol0_sim = sim_phase_t[np.flatnonzero(sim_phase == POLICY)[0]] - t_hl
    T = R[:, 0] - t_hl
    j = np.searchsorted(tp, T - t_pol0_sim, side="right") - 1
    on = (j >= 0) & (T - t_pol0_sim <= tp[-1]) & (phase == POLICY)
    mk = np.where(on[:, None], tgt6[np.clip(j, 0, len(tp) - 1), :3], np.nan)

    # real drone's estimate on the same clock (real log t[0] = its HL takeoff command)
    real_est = z["log"][:, 0, :3]
    ri = np.clip(np.searchsorted(t_real, T), 0, len(t_real) - 1)
    real = np.where(((T >= 0) & (T <= t_real[-1]))[:, None], real_est[ri], np.nan)

    r3 = lambda a: [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in a]  # noqa: E731
    out = {
        "name": a.name or src.name, "source": str(src), "policy": str(pol_path), "seed": a.seed, "hz": 100,
        "frame": "takeoff frame: x forward, y left, z up [m]; t = 0 at the HL takeoff command",
        "real_land_offset": None, "room": rm, "phases": list(PHASES),
        "path": r3(tgt6[:, :3][::5]),
        "t": [round(float(v), 3) for v in T],
        "pos": r3(R[:, 1:4]), "rpy": r3(R[:, 4:7]), "est": r3(R[:, 7:10]), "motors": [int(v) for v in R[:, 10]],
        "phase": [int(v) for v in phase], "marker": r3(mk), "real_est": r3(real),
        "events": [{"t": round(e["t"] - t_hl, 3), "action": e.get("action"), "reason": e.get("reason")}
                   for e in res.events if e.get("action") not in (None, "none")],
    }
    OUT.mkdir(exist_ok=True)
    name = out["name"]
    (OUT / f"{name}.json").write_text(json.dumps(out, separators=(",", ":")))
    idx = sorted(p.stem for p in OUT.glob("*.json") if p.name != "index.json")
    (OUT / "index.json").write_text(json.dumps(idx))
    pos = R[:, 1:4][np.isfinite(mk).all(1)]
    err = np.linalg.norm(pos[:, :2] - mk[np.isfinite(mk).all(1)][:, :2], axis=1)
    print(f"replay -> {OUT / (name + '.json')}  ({len(T)} frames, {T[-1]:.1f} s; sim run {res.dir}, ok={res.ok})")
    if len(err):
        print(f"sim truth vs marker: median {np.median(err) * 100:.1f} cm, max {err.max() * 100:.1f} cm; final sim "
              f"position {np.round(R[-1, 1:4], 2).tolist()}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
