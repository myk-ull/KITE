"""Fly calibration flights C1-C5 through ``deploy.runner.FlightRunner`` (hardware or the sim_link twin), with the
safety layer always on, then ask for the tape/camera measurements and store them in the flight's meta.json.

    # simulator (sim_link, as fast as possible; measurements filled in from ground truth)
    .venv/bin/python -m calib.run C3 --sim --fast
    # hardware, one drone (calibration flights are flown one drone at a time)
    .venv/bin/python -m calib.run C1 --uris radio://0/80/2M/E7E7E7E701 --room -2.5 2.5 -2.5 2.5 2.7 \\
        --takeoff-xy 0 0 --heights 0.5 1.0 2.0 --durations 10 30 --repeat 4
    .venv/bin/python -m calib.run C4 --uris radio://0/80/2M/E7E7E7E701 --room ... --takeoff-xy 0 0

Afterwards: ``python -m calib.fit flights/*_calib_*`` and ``python -m calib.replay <flight dir>``.

Per flight: HL takeoff to the flight's height, 1 s settle, handover to ``calib.flights.CalibPolicy`` (expert hold
+ scheduled injections; injections only when settled, aborted beyond 30 deg / 0.6 m), HL land after the schedule.
C4 logs ``acc.z`` (and ``stabilizer.thrust``) in an extra log block (needed for the motor time constant).
Before the first flight: mark the takeoff spot on the floor with a tape cross, put the drone on it facing +x of
the room (the measurements are taken in that frame: x = forward, y = left).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .flights import FLIGHTS, CalibPolicy, FlightSpec, ask_measurements, c2_windows, mark_windows

CALIB_EXTRA_VARS = {"C4": [("acc.z", "FP16"), ("stabilizer.thrust", "FP16")],
                    "C3": [("acc.z", "FP16")]}
FW_PARAMS = ["pid_attitude.roll_kp", "pid_attitude.roll_ki", "pid_attitude.roll_kd", "pid_attitude.pitch_kp",
             "pid_attitude.pitch_ki", "pid_attitude.pitch_kd", "pid_rate.roll_kp", "pid_rate.roll_ki",
             "pid_rate.roll_kd", "pid_rate.pitch_kp", "pid_rate.pitch_ki", "pid_rate.pitch_kd",
             "stabilizer.estimator", "stabilizer.controller", "deck.bcFlow2"]


def build_specs(a) -> list[FlightSpec]:
    if a.flight == "C1":
        # two hover durations per height (audit-ml M3: separates sqrt(T) noise from a slow bias); the durations are
        # interleaved so battery state and time of day are not confounded with duration
        hs = a.heights or [0.5, 1.0, 2.0]
        ds = a.durations or [10.0, 30.0]
        return [FLIGHTS["C1"](h, hold_s=d) for _ in range(a.repeat) for h in hs for d in ds]
    kw = {}
    if a.height is not None:
        kw["height"] = a.height
    if a.flight == "C2" and a.dist is not None:
        kw["dist"] = a.dist
    return [FLIGHTS[a.flight](**kw) for _ in range(a.repeat)]


class _SimTruthTargets:
    """Target schedule for the runner (spec targets for every drone); in --sim it also records the true position
    during C2 far-point holds (stands in for the camera measurement)."""

    def __init__(self, spec: FlightSpec, n: int, world=None):
        self.spec, self.n, self.world = spec, n, world
        self.far = {}

    def __call__(self, t, logs=None):
        if self.world is not None:
            for j, (t0, t1) in enumerate(mark_windows(self.spec)):
                if t0 <= t < t1:
                    self.far.setdefault(f"mark{j}", []).append(self.world.truth()["pos_takeoff"][:, :2].copy())
        if self.world is not None and self.spec.name == "C2":
            for ax, hw, fw in c2_windows(self.spec):
                for key, (t0, t1) in (("home", hw), ("far", fw)):
                    if t0 <= t < t1:
                        col = 0 if ax == "x" else 1
                        self.far.setdefault(f"{key}_{ax}", []).append(
                            self.world.truth()["pos_takeoff"][:, col].copy())
        return np.tile(self.spec.target_at(t), (self.n, 1))

    def as_list(self):
        return [[float(ts), list(map(float, p))] for ts, p in self.spec.holds]


def fly_one(spec: FlightSpec, a, links, clock, world=None, input_fn=input) -> tuple:
    from deploy.runner import FlightRunner, update_metadata
    from deploy.safety import KeyboardKillSwitch, KillSwitch, RoomConfig
    n = len(links)
    pol = CalibPolicy(n, spec, hz=a.rate, cue_fn=None if world is not None else (lambda m: print("\a" + m, flush=True)))
    targets = _SimTruthTargets(spec, n, world)
    room = RoomConfig(margin_xy=a.margin) if a.room is None else RoomConfig(
        x=(a.room[0], a.room[1]), y=(a.room[2], a.room[3]), height=a.room[4], margin_xy=a.margin)
    takeoff_xy = world.takeoff_xy() if world is not None else np.asarray(a.takeoff_xy, float).reshape(n, 2)
    kill = KillSwitch() if (a.no_keyboard or world is not None) else KeyboardKillSwitch()
    runner = FlightRunner(links, pol, targets, rate_hz=a.rate, room=room, takeoff_xy=takeoff_xy, clock=clock,
                          name=f"calib_{spec.name}_h{spec.height:.1f}", out_dir=a.out, takeoff="hl",
                          takeoff_height=spec.height, takeoff_duration=max(2.0, spec.height / 0.4),
                          flight_time_s=spec.duration + 0.5, fallback="expert", kill_switch=kill,
                          metadata={"calib_spec": spec.to_dict(), "argv": sys.argv}, verbose=not a.quiet)
    try:
        res = runner.run()
    finally:
        kill.close()
    params = []
    for L in links:
        try:
            params.append(L.read_params(FW_PARAMS))
        except Exception as e:                                  # pragma: no cover - hardware only
            params.append({"error": repr(e)})
    drones = []
    for i in range(n):
        d = pol.drone_meta(i)
        if world is not None:
            meas = _sim_measurements(world, i, targets, a.sim_tape_sigma, np.random.default_rng(a.seed + i))
        else:
            print(f"\n=== drone {i} ({links[i].name}) landed. Measure from the takeoff mark. ===")
            meas = ask_measurements(spec, input_fn=input_fn)
        d["measured"] = meas
        if world is not None:
            d["true_params"] = world.env.params.row(i)
        d["firmware_params"] = params[i]
        drones.append(d)
    update_metadata(res.dir, calib={"drones": drones, "flight": spec.name})
    return res, drones


def _sim_measurements(world, i, targets, tape_sigma, rng) -> dict:
    tr = world.truth()["pos_takeoff"][i]
    out = {"landing_x_m": float(tr[0] + rng.normal(0, tape_sigma)),
           "landing_y_m": float(tr[1] + rng.normal(0, tape_sigma)), "weight_kg": None, "notes": "sim truth"}
    for key, vals in targets.far.items():
        if key.startswith("mark"):
            xy = np.mean([v[i] for v in vals], axis=0)
            out[f"{key}_x_m"] = float(xy[0] + rng.normal(0, 2 * tape_sigma))
            out[f"{key}_y_m"] = float(xy[1] + rng.normal(0, 2 * tape_sigma))
            continue
        out[f"{key}_true_m"] = float(np.mean([v[i] for v in vals]) + rng.normal(0, 2 * tape_sigma))
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight", choices=sorted(FLIGHTS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--uris", nargs="+")
    src.add_argument("--sim", action="store_true")
    ap.add_argument("--n", type=int, default=1, help="sim drones (default 1)")
    ap.add_argument("--fast", action="store_true", help="--sim: no real-time pacing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--override", default=None, help="--sim: cfsim param_overrides JSON for the twin")
    ap.add_argument("--sim-tape-sigma", type=float, default=0.01)
    ap.add_argument("--height", type=float, default=None, help="hold height (C2-C5, default 1.0 m)")
    ap.add_argument("--heights", type=float, nargs="+", default=None, help="C1 heights (default 0.5 1.0 2.0)")
    ap.add_argument("--dist", type=float, default=None, help="C2 distance (default 2 m)")
    ap.add_argument("--durations", type=float, nargs="+", default=None, help="C1 hover durations [s] (default 10 30)")
    ap.add_argument("--repeat", type=int, default=1, help="repeat the flight (C1: per height and duration)")
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--room", nargs=5, type=float, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "HEIGHT"))
    ap.add_argument("--margin", type=float, default=1.0, help="geofence margin [m] (>= 0.5)")
    ap.add_argument("--takeoff-xy", nargs="+", type=float, default=None)
    ap.add_argument("--out", default="flights")
    ap.add_argument("--no-keyboard", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv=None, input_fn=input):
    a = build_parser().parse_args(argv)
    if a.margin < 0.5:
        raise SystemExit("--margin must be >= 0.5 m")
    import json
    specs = build_specs(a)
    extra = CALIB_EXTRA_VARS.get(a.flight, [])
    dirs = []
    for j, spec in enumerate(specs):
        world = None
        if a.sim:
            from deploy.sim_link import SimWorld
            # a charged battery (soc0 = 1) like on the calibration day; the rest of cfsim's randomisation stays on
            ek = {"param_overrides": {"soc0": 1.0, **(json.loads(a.override) if a.override else {})}}
            world = SimWorld(n_drones=a.n, seed=a.seed + j, pacing="fast" if a.fast else "realtime",
                             cmd_hz=int(round(a.rate)), env_kwargs=ek, extra_log_vars=extra)
            links, clock = world.links, world.clock
        else:
            if a.takeoff_xy is None:
                raise SystemExit("--takeoff-xy is required on hardware")
            from deploy.cflib_link import CflibLink, init_drivers
            init_drivers()
            links = [CflibLink(u, name=f"cf{i}", extra_log_vars=extra) for i, u in enumerate(a.uris)]
            clock = links[0].clock
            for L in links[1:]:
                L.clock = clock
            if j > 0:
                input_fn(f"\nflight {j + 1}/{len(specs)} ({spec.note}): put the drone back on the takeoff mark "
                         "facing +x (swap the battery if below 3.8 V), then press ENTER ")
        try:
            res, drones = fly_one(spec, a, links, clock, world, input_fn)
        finally:
            for L in links:
                try:
                    L.close()
                except Exception:
                    pass
        dirs.append(str(res.dir))
        skipped = sum(e["status"] != "done" for d in drones for e in d["events"] if e.get("channel") != "vbat_stop")
        print(f"{spec.name} h={spec.height}: {'OK' if res.ok else 'NOT OK'} -> {res.dir}"
              + (f"  ({skipped} injections skipped/aborted)" if skipped else ""))
    print("\nnext: .venv/bin/python -m calib.fit " + " ".join(dirs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
