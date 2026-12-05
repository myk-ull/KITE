"""Crazyflie side of a synchronised two-drone game recreation (driven by airleague's real/live/stage.py).

    .venv/bin/python -m deploy.sync_fly --game <games>/hit-seed5-ep42 --uris radio://0/50/2M/E7E7E7E701 \
        --room -3 3 -3 3 3 --margin 0.5
    .venv/bin/python -m deploy.sync_fly --game <games>/hit-seed5-ep42 --sim       # the cfsim twin, real time

It takes off at its mark (the game's ``crazyflie_takeoff_mark_room_m``) to the game's start height, hands over to
MLP #2 holding the start point, and prints ``@@READY`` once it has held that point for ``--ready-s``. It then waits for
``GO <t>`` on stdin, where t is a wall-clock ``time.time()`` instant (shared by every process on this machine;
``time.monotonic()`` is NOT: it differs between Python builds on macOS): from
t on it plays the game's target stream at real time (``crazyflie_targets.json`` with its built-in hold removed; the
file already runs ``crazyflie_lead_s`` ahead of the game clock), holds the last point for ``--end-hold-s`` and lands.
Other stdin lines: ``LAND`` (gentle landing now), ``ESTOP`` (motors off now). Status lines all start with ``@@``.
No keyboard here: the launcher owns the keys and forwards them.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .fly import load_policy
from .runner import FlightRunner, PreflightError
from .safety import KillSwitch, RoomConfig

READY_TOL_M = 0.15


def say(*parts):
    print("@@" + " ".join(str(p) for p in parts), flush=True)


class GameTargets:
    """Start point until GO, then the game's target stream on the monotonic clock (piecewise constant, as recorded)."""

    def __init__(self, game_dir: Path, ready_s: float, end_hold_s: float, stop_at: float | None = None):
        meta = json.loads((game_dir / "game.json").read_text())
        rows = json.loads((game_dir / "crazyflie_targets.json").read_text())
        hold = float(meta.get("crazyflie_hold_s", 0.0))
        self.meta = meta
        self.start = np.asarray(rows[0][1], float)
        game = [(float(t) - hold, np.asarray(p, float)) for t, p in rows if float(t) >= hold - 1e-9]
        if stop_at is not None:                                       # cut before the drones get close (launcher)
            game = [g for g in game if g[0] <= stop_at + 1e-9] or game[:1]
        self.t = np.array([g[0] for g in game])
        self.P = np.stack([g[1] for g in game])
        self.duration = float(self.t[-1])
        self.ready_s, self.end_hold_s = ready_s, end_hold_s
        self.go = None                     # monotonic start time of the game clock
        self.ready = False
        self._held_since = None
        self.done = threading.Event()
        self.mark = np.zeros(3)            # takeoff mark in the room frame (for @@POS)
        self.go_wall = None                # GO as wall-clock time.time()
        self.clock_pair = None             # (time.time(), t_policy) at the first call after GO: maps logs to wall
        self._pos_t = 0.0

    def points(self, n):                  # every target, for the runner's pre-flight fence check
        return np.stack([np.broadcast_to(p, (n, 3)) for p in np.vstack([self.start, self.P])])

    def __call__(self, t_policy, logs=None):
        now = time.monotonic()
        if logs is not None and now - self._pos_t >= 0.1:              # own estimate, room frame, 10 Hz
            self._pos_t = now
            p = np.asarray(logs)[0, :3] + self.mark
            print(f"@@POS {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}", flush=True)
        if self.go is None or now < self.go:
            if not self.ready and logs is not None:
                near = np.linalg.norm(np.asarray(logs)[0, :3] - self.start) < READY_TOL_M
                self._held_since = (self._held_since or now) if near else None
                if self._held_since is not None and now - self._held_since >= self.ready_s:
                    self.ready = True
                    say("READY", f"holding start {np.round(self.start, 2).tolist()}")
            return self.start[None, :].copy()
        tau = now - self.go
        if self.clock_pair is None:
            self.clock_pair = (time.time(), float(t_policy))
        if tau > self.duration + self.end_hold_s:
            self.done.set()
        i = max(0, int(np.searchsorted(self.t, tau, side="right")) - 1)
        return self.P[i][None, :].copy()


class StdinSwitch(KillSwitch):
    """Kill switch driven by the launcher over stdin (LAND / ESTOP), plus a land request when the game is done."""

    def __init__(self, targets: GameTargets):
        super().__init__()
        self.targets = targets
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            w = line.split()
            if not w:
                continue
            if w[0] == "GO" and len(w) == 2:                     # wall-clock instant (time.time(), shared by
                self.targets.go = time.monotonic() + (float(w[1]) - time.time())   # all processes; monotonic is not)
                self.targets.go_wall = float(w[1])
                say("GO_ACK", f"starts in {self.targets.go - time.monotonic():.2f} s")
            elif w[0] == "LAND":
                self.request_land("launcher: land")
            elif w[0] == "ESTOP":
                self.trigger("launcher: emergency stop")
        self.trigger("launcher went away (stdin closed)")     # parent died: never fly on unsupervised

    def poll(self, t):
        if self.targets.done.is_set():
            self.request_land("game path finished")
        return super().poll(t)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True, type=Path, help="game folder: crazyflie_targets.json + game.json")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--uris", nargs=1)
    src.add_argument("--sim", action="store_true", help="fly the cfsim twin through sim_link, in real time")
    ap.add_argument("--policy", default="models/track/student.npz")
    ap.add_argument("--room", nargs=5, type=float, default=[-3, 3, -3, 3, 3.0], metavar=("XMIN", "XMAX", "YMIN", "YMAX", "H"))
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--takeoff-xy", nargs=2, type=float, default=None, help="default: the game's Crazyflie mark")
    ap.add_argument("--takeoff-duration", type=float, default=1.8)
    ap.add_argument("--land-duration", type=float, default=2.5)
    ap.add_argument("--land-cutoff", type=float, default=0.08)
    ap.add_argument("--ready-s", type=float, default=1.0, help="hold the start point this long before READY")
    ap.add_argument("--end-hold-s", type=float, default=1.0, help="hold the last point this long, then land")
    ap.add_argument("--stop-at", type=float, default=None, help="end the game path at this game time (s), then land")
    ap.add_argument("--max-wait-s", type=float, default=90.0, help="land if no GO arrives within this")
    ap.add_argument("--log-flow", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    targets = GameTargets(a.game, a.ready_s, a.end_hold_s, a.stop_at)
    meta = targets.meta
    z0 = float(targets.start[2])
    top = float(max(targets.P[:, 2].max(), z0))
    if top > 2.0 + 1e-6:
        say("REFUSED", f"the game climbs to {top:.2f} m > 2.0 m")
        return 2
    mark = a.takeoff_xy or meta["crazyflie_takeoff_mark_room_m"]
    targets.mark = np.asarray([float(mark[0]), float(mark[1]), 0.0])
    room = RoomConfig(x=(a.room[0], a.room[1]), y=(a.room[2], a.room[3]), height=a.room[4], margin_xy=a.margin)
    policy = load_policy(a.policy, 1, 100.0)
    kill = StdinSwitch(targets)
    if a.sim:
        from .sim_link import SimWorld
        world = SimWorld(n_drones=1, seed=a.seed, pacing="realtime", cmd_hz=100)
        links, clock = world.links, world.clock
        truth = []
        step0 = world._step

        def step_and_record():                   # sim truth per 10 ms step, wall-stamped (for the replay viewer)
            step0()
            tr = world.truth()
            truth.append((time.time(), *tr["pos_takeoff"][0], *np.degrees(tr["rpy"][0]), float(tr["motors_on"][0])))
        world._step = step_and_record
    else:
        truth = None
        from .cflib_link import CflibLink, init_drivers
        from .fly import FLOW_LOG_VARS
        init_drivers()
        links = [CflibLink(a.uris[0], name="cf0", extra_log_vars=FLOW_LOG_VARS if a.log_flow else ())]
        clock = links[0].clock
    flight_s = a.max_wait_s + targets.duration + a.end_hold_s + 5.0      # the switch lands it before this
    runner = FlightRunner(
        links, policy, targets, rate_hz=100.0, room=room, takeoff_xy=np.asarray([mark], float), clock=clock,
        name=f"stage_{a.game.name}{'_sim' if a.sim else ''}", out_dir="flights", takeoff="hl",
        takeoff_height=z0, takeoff_duration=a.takeoff_duration, land_duration=a.land_duration or None,
        land_cutoff=a.land_cutoff or None, flight_time_s=flight_s, fallback=None, kill_switch=kill, verbose=False,
        metadata={"argv": sys.argv, "game": str(a.game), "stage": True})
    say("INFO", f"Crazyflie mark {np.round(mark, 3).tolist()} (room), start height {z0:.2f} m, game {targets.duration:.2f} s,"
                f" heights {targets.P[:, 2].min():.2f}-{top:.2f} m, {'SIM' if a.sim else a.uris[0]}")
    t_launch = time.monotonic()

    def watchdog():                                  # no GO in time: land rather than hover forever
        while not kill.land_requested() and kill.poll(0) is None:
            if targets.go is None and time.monotonic() - t_launch > a.max_wait_s:
                kill.request_land(f"no GO within {a.max_wait_s:.0f} s")
            time.sleep(0.2)
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        res = runner.run()
    except PreflightError as e:
        say("REFUSED", str(e).replace("\n", " | "))
        return 2
    finally:
        for L in links:
            try:
                L.close()
            except Exception:
                pass
    stage = {"game": str(a.game), "go_wall": targets.go_wall, "clock_pair": targets.clock_pair,
             "mark": targets.mark.tolist(), "stop_at": a.stop_at, "sim": bool(a.sim)}
    (Path(res.dir) / "stage.json").write_text(json.dumps(stage))
    if truth:
        np.save(Path(res.dir) / "sim_truth.npy", np.asarray(truth))      # wall, pos (takeoff frame), rpy deg, motors
    bad = [f"{e['kind']}: {e['reason']}" for e in res.events if e["kind"] not in ("info",) and e.get("action") != "none"]
    say("DONE", "ok" if res.ok else "not-ok", res.dir, ("; ".join(bad))[:300])
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
