"""Tello side of a synchronised two-drone game recreation (driven by real/live/stage.py; airleague venv).

    .venv/bin/python real/live/tello_side.py --game <games>/hit-seed5-ep42            # real Tello (Wi-Fi joined)
    .venv/bin/python real/live/tello_side.py --game <games>/hit-seed5-ep42 --sim      # simulated Tello, real time

Uses the Tello player's own steps (real/tello/alloy_hackathon_drone/player.py): connect, preflight, takeoff, climb to
the path start, lead-in, play. Between the climb and the lead-in it prints ``@@READY`` and hovers until ``GO <t>``
arrives on stdin (t = wall-clock ``time.time()``, shared by every process). The lead-in starts ``lead_in_s`` before t,
so the path itself (the game clock) starts at t, together with the Crazyflie. stdin ``LAND`` lands, ``ESTOP`` cuts
the motors. The takeoff mark is the game's ``tello_takeoff_mark_room_m`` (point A), overriding room.json.

``--sim`` replaces the Tello with a kinematic stand-in (sticks -> velocity with a 0.3 s lag, takeoff / up / go
commands) and uses real/live/tello_sim_room.json, whose numbers are placeholders for the simulation ONLY.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAYER = HERE.parents[0] / "tello" / "alloy_hackathon_drone"
sys.path.insert(0, str(PLAYER))
import bootstrap  # noqa: E402

bootstrap.install()
import player as P  # noqa: E402  (the Tello player's own functions)
from config import flight_blockers, load_config  # noqa: E402
from log import FlightLog  # noqa: E402
from track import PlanState, Publisher  # noqa: E402
from trajectory import load_trajectory  # noqa: E402

SIM_ROOM = HERE / "tello_sim_room.json"


def say(*parts):
    print("@@" + " ".join(str(p) for p in parts), flush=True)


# ------------------------------------------------------------------------------------------------ simulated Tello
@dataclasses.dataclass
class _State:
    flying: bool


class FakeTello:
    """Kinematic stand-in for tello_lib.TelloFlyer (only what player.py uses). Room frame, yaw fixed at 0."""

    host = "127.0.0.1"

    def __init__(self, setup, mark):
        self.setup, self.command_observer = setup, None
        self.pos = [float(mark[0]), float(mark[1]), 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.cmd = (0, 0, 0, 0)
        self.flying = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t = time.monotonic()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):                                         # 50 Hz: sticks -> velocity (first-order 0.3 s) -> position
        ax = self.setup.axis
        while not self._stop.wait(0.02):
            with self._lock:
                now = time.monotonic()
                dt, self._t = now - self._t, now
                if not self.flying:
                    self.vel = [0.0, 0.0, 0.0]
                    continue
                g = self.setup.rc_m_per_s_per_stick
                lr, fb, ud, _ = self.cmd
                want = [lr * g * ax.rc_right[k] + fb * g * ax.rc_forward[k] + ud * g * ax.rc_up[k] for k in range(3)]
                a = min(1.0, dt / 0.3)
                self.vel = [v + a * (w - v) for v, w in zip(self.vel, want)]
                self.pos = [p + v * dt for p, v in zip(self.pos, self.vel)]

    def _move(self, d, speed_m_s):                          # blocking straight move (takeoff / up / down / go)
        with self._lock:
            start = list(self.pos)
        dist = math.sqrt(sum(x * x for x in d))
        T = max(0.3, dist / max(speed_m_s, 0.05))
        t0 = time.monotonic()
        while (f := min(1.0, (time.monotonic() - t0) / T)) < 1.0:
            with self._lock:
                self.pos = [s + f * x for s, x in zip(start, d)]
            time.sleep(0.02)
        with self._lock:
            self.pos = [s + x for s, x in zip(start, d)]

    def connect(self):
        pass

    def send_once(self, command, timeout=None):
        w = command.split()
        if w[0] in ("up", "down"):
            self._move([0, 0, (1 if w[0] == "up" else -1) * int(w[1]) / 100.0], 0.5)
        elif w[0] == "go":
            x, y, z, s = (int(v) for v in w[1:5])
            ax = self.setup.axis
            d = [(x * ax.go_x[k] + y * ax.go_y[k] + z * ax.go_z[k]) / 100.0 for k in range(3)]
            self._move(d, s / 100.0)
        return {"sdk?": "30", "battery?": "90"}.get(command, "ok")

    def state(self):
        return _State(self.flying)

    def latest_state(self):
        with self._lock:
            h = round(self.pos[2] * 100)
            f = {"h": h, "tof": h + 10, "bat": 90, "yaw": 0, "pitch": 0, "roll": 0,
                 "vgx": round(self.vel[0] * 10), "vgy": round(self.vel[1] * 10), "vgz": round(self.vel[2] * 10)}
        return time.monotonic(), "sim", f

    def takeoff(self):
        self.flying = True
        self._move([0, 0, 0.8], 0.5)

    def set_rc(self, a, b, c, d):
        self.cmd = (a, b, c, d)

    def hover(self):
        self.cmd = (0, 0, 0, 0)

    def land(self):
        self.cmd = (0, 0, 0, 0)
        self._move([0, 0, -self.pos[2]], 0.4)
        self.flying = False

    def wait_until_landed(self, timeout_s=12.0):
        pass

    def emergency(self):
        self.flying = False
        self.cmd = (0, 0, 0, 0)
        self.pos[2] = 0.0

    def pause_commands(self, paused):
        pass

    def shutdown(self):
        self._stop.set()


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True, type=Path)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--config", type=Path, default=None, help="room.json (default: the player's; --sim: the sim one)")
    ap.add_argument("--method", choices=("A", "B"), default="B")
    ap.add_argument("--ssid", default="", help="join this Tello Wi-Fi first (optional)")
    ap.add_argument("--stop-at", type=float, default=None, help="end the path at this game time (s), then land")
    ap.add_argument("--max-wait-s", type=float, default=90.0)
    a = ap.parse_args(argv)

    game = json.loads((a.game / "game.json").read_text())
    mark = game["tello_takeoff_mark_room_m"]
    setup = load_config(a.config or (SIM_ROOM if a.sim else None))
    setup = dataclasses.replace(setup, takeoff_mark_m=(float(mark[0]), float(mark[1]), 0.0))
    loaded = load_trajectory(a.game / "tello.json", setup, a.method)
    if loaded.file_failures:
        say("REFUSED", "tello.json: " + "; ".join(loaded.file_failures))
        return 2
    if a.stop_at is not None:                                 # cut before the drones get close (launcher)
        t0 = loaded.samples[0].t
        kept = [x for x in loaded.samples if x.t - t0 <= a.stop_at + 1e-9]
        loaded = dataclasses.replace(loaded, samples=kept if len(kept) >= 2 else loaded.samples[:2])
    blockers = flight_blockers(setup)
    if blockers:
        say("REFUSED", f"room config {setup.path} has OPEN items: " + " | ".join(blockers))
        return 2
    s0, s1 = loaded.samples[0], loaded.samples[-1]
    say("INFO", f"Tello mark {[round(v, 3) for v in mark]} (room), path start {[round(v, 2) for v in s0.pos]}, "
                f"{s1.t - s0.t:.2f} s, method {a.method}, lead-in {setup.lead_in_s} s, {'SIM' if a.sim else 'REAL'}")

    control = P.Control()
    go = {"t": None}

    def read_stdin():
        for line in sys.stdin:
            w = line.split()
            if not w:
                continue
            if w[0] == "GO" and len(w) == 2:
                go["t"] = float(w[1])
                say("GO_ACK", f"starts in {go['t'] - time.time():.2f} s")
            elif w[0] == "LAND":
                control.land.set()
            elif w[0] == "ESTOP":
                control.emergency.set()
                if flyer is not None:
                    flyer.emergency()
        control.emergency.set()                               # launcher gone: stop
        if flyer is not None:
            flyer.emergency()

    flyer = None
    trace = []
    log = FlightLog("stage", f"{a.game.name}{'_sim' if a.sim else ''}")
    publisher = None
    code = 1
    try:
        log.header(check="stage", method=a.method, config=setup.public(), trajectory=str(loaded.source))
        log.plan([P._room_row(s) for s in loaded.samples])
        flyer = FakeTello(setup, mark) if a.sim else P._connect(a.ssid, log)
        control.host = flyer.host
        threading.Thread(target=read_stdin, daemon=True).start()
        plan = PlanState(samples=loaded.samples)
        publisher = Publisher(flyer, setup, log, plan)
        publisher.start()


        def report():                    # @@POS 10 Hz. Sim: the stand-in's true position. Real: the player's plan
            import api                   # position, dead-reckoned when the speed scales are set (no absolute fix)
            k = 0
            while not control.done.is_set():
                if a.sim:
                    with flyer._lock:
                        p, fly = tuple(flyer.pos), flyer.flying
                else:
                    m = api.latest.get()
                    p, fly = (None, False) if m is None else (m.pos, m.flying)
                    if m is not None and m.plan_error is not None:
                        p = tuple(p[j] + m.plan_error[j] for j in range(3))
                if p is not None:
                    trace.append((time.time(), *p, int(fly)))
                    if fly and k % 5 == 0:
                        print(f"@@POS {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}", flush=True)
                k += 1
                time.sleep(0.02)
        threading.Thread(target=report, daemon=True).start()
        arrived, _raw, fields = flyer.latest_state()                     # preflight (player._preflight without input)
        if arrived is None or not fields:
            raise RuntimeError("no Tello state stream")
        if setup.low_battery_pct is not None and float(fields.get("bat", 0)) < setup.low_battery_pct:
            raise RuntimeError(f"battery {fields.get('bat')}% < {setup.low_battery_pct}%")
        P._capture_yaw(flyer, plan)
        P._takeoff(flyer, plan)
        P._climb(flyer, setup, plan, loaded.samples, log, control)
        say("READY", f"hovering at the path start, battery {fields.get('bat')}%")
        t_ready = time.time()
        while go["t"] is None:
            if control.emergency.is_set() or control.land.is_set():
                raise RuntimeError("stopped before GO")
            if time.time() - t_ready > a.max_wait_s:
                raise RuntimeError(f"no GO within {a.max_wait_s:.0f} s")
            time.sleep(0.01)
        lead = float(setup.lead_in_s or 0.0)
        while time.time() < go["t"] - lead:                   # the lead-in ends exactly at GO
            if control.emergency.is_set() or control.land.is_set():
                break
            time.sleep(0.002)
        log.event("go", wall=go["t"], lead_in_s=lead)
        stop = P._lead_in(flyer, setup, plan, loaded.samples, control, publisher)
        say("PATH", f"path started {time.time() - go['t']:+.3f} s from GO")
        if stop is None:
            stop = P._play(flyer, setup, plan, loaded.samples, a.method, control, publisher)
        if control.emergency.is_set():
            flyer.emergency()
            log.event("emergency")
            say("DONE", "not-ok", "emergency")
            return 1
        if flyer.state().flying:
            P._land(flyer, log, stop or "end")
        code = 0 if stop is None else 1
        say("DONE", "ok" if code == 0 else "not-ok", stop or "path finished", log.path)
        return code
    except Exception as ex:
        say("DONE", "not-ok", f"failed: {ex}")
        log.event("failed", error=str(ex))
        if flyer is not None and flyer.state().flying and not control.emergency.is_set():
            try:
                P._land(flyer, log, "fault")
            except Exception as land_error:
                print(f"Land failed: {land_error}", flush=True)
        return 1
    finally:
        control.done.set()
        try:                                                  # sidecar for the two-drone replay viewer
            Path(str(log.path) + ".stage.json").write_text(json.dumps({
                "game": str(a.game), "go_wall": go["t"], "sim": a.sim, "stop_at": a.stop_at,
                "source": "sim truth" if a.sim else "player plan position (+ dead reckoning when set)",
                "plan": [[x.t - loaded.samples[0].t, *x.pos] for x in loaded.samples],
                "trace": [list(r) for r in trace]}))
        except Exception as ex:
            print(f"replay sidecar not written: {ex}", flush=True)
        if publisher is not None:
            publisher.stop()
        if flyer is not None:
            try:
                flyer.shutdown()
            except Exception:
                pass
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
