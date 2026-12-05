"""One command for a two-drone game recreation: the Tello flies the fixed-wing's path, the Crazyflie (MLP #2) the
quad's, both starting their paths at the same instant at real time (length / 50, time x1).

    # both simulated (Crazyflie = cfsim twin, Tello = kinematic stand-in), real time:
    .venv/bin/python real/live/stage.py hit-seed5-ep42 --sim
    # real drones (Mac on the Tello's Wi-Fi, Crazyradio plugged in):
    .venv/bin/python real/live/stage.py hit-seed5-ep42 --uri radio://0/50/2M/E7E7E7E701

What happens: it prints both marks (A = Tello, B = Crazyflie, room frame from the floor centre, both facing +x) and
waits for ONE Enter. Then both take off at the same time and climb to their path starts (Crazyflie: HL takeoff, then
MLP #2 holds the start; Tello: the player's takeoff + climb). When BOTH report READY it sends one GO time (wall clock,
--go-delay s ahead) to both: the Tello's lead-in ends and the Crazyflie's target stream starts exactly then. Each lands
at the end of its path.

Keys (this terminal, the only keyboard for both drones):
  space / e / Esc / Ctrl-C   EMERGENCY: motors off on both (they fall)
  l / q                      land both now
If either side fails or exits before its path is done, the other is told to land.

NO CONTACT. The recorded games end in a tag, so the two paths meet (closest planned centre distance 0.01-0.17 m).
Before takeoff this works out, from both planned paths, the last instant both can keep flying with the drones at
least --min-sep apart, allowing either drone to be up to --slack-s ahead of or behind its plan (the Crazyflie trails
its target stream by crazyflie_lead_s = 0.45 s, the Tello's rc response lags). Both paths are cut there (--stop-at on
both sides): each stops and lands where it is, at the same moment. The stop point must also be --min-sep apart
horizontally, so neither lands onto the other. It refuses if the marks, the path starts or the first --slack-s are
already closer than --min-sep. In flight, both sides report positions (@@POS: Crazyflie = its own estimate; Tello =
the player's plan position, dead-reckoned when the speed scales are set); if they come within --guard-sep the
launcher lands both. Neither drone knows where the other really is, so the planned cut is the real protection.

--min-sep 0.6 m is an ESTIMATE: contact distance 0.14 m (half-spans: Tello 98 x 92.5 mm incl. guards -> 0.067 m;
Crazyflie 2.1 92 mm motor-to-motor diagonal / 2 + 23 mm prop radius -> 0.069 m) + about 0.2 m position error per drone
(hand-placed marks, Flow-deck / Tello VPS dead reckoning over ~10 s, not measured together) + room for the Tello's
downwash on the 27 g Crazyflie. Raise it if you see larger drift.

The Crazyflie side runs in cfsim's own venv (cflib, numba): --cfsim (default ~/cfsim, else external/cfsim).
"""
from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import termios
import threading
import time
import tty
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GAMES = REPO / "real" / "tello" / "alloy_hackathon_drone" / "trajectories" / "games"


CONTACT_M = 0.14            # Tello half-span 0.067 + Crazyflie half-span 0.069 (datasheets; see the docstring)


def _paths(gdir: Path):
    """Both planned paths in the room frame on one game clock (0 = GO): Tello plan, Crazyflie targets."""
    sys.path.insert(0, str(HERE.parents[0] / "tello" / "alloy_hackathon_drone"))
    import dataclasses
    import bootstrap
    bootstrap.install()
    from config import load_config
    from trajectory import load_trajectory
    import numpy as np
    game = json.loads((gdir / "game.json").read_text())
    setup = dataclasses.replace(load_config(HERE / "tello_sim_room.json"),            # geometry only
                                takeoff_mark_m=(*map(float, game["tello_takeoff_mark_room_m"]), 0.0))
    smp = load_trajectory(gdir / "tello.json", setup, "B").samples
    tt = np.array([x.t for x in smp]) - smp[0].t
    tp = np.array([x.pos for x in smp])
    rows = json.loads((gdir / "crazyflie_targets.json").read_text())
    hold = float(game.get("crazyflie_hold_s", 0.0))
    B = [*map(float, game["crazyflie_takeoff_mark_room_m"]), 0.0]
    ct = np.array([r[0] - hold for r in rows if r[0] >= hold - 1e-9])
    cp = np.array([r[1] for r in rows if r[0] >= hold - 1e-9]) + B
    return game, tt, tp, ct, cp


def plan_stop(gdir: Path, min_sep: float, slack_s: float, dt: float = 0.02):
    """Latest game time both can fly to with every pairing inside +-slack_s at least min_sep apart (3-D), and the
    stop point min_sep apart horizontally (they land straight down). Returns (t_stop, report dict)."""
    import numpy as np
    game, tt, tp, ct, cp = _paths(gdir)
    T_end = min(tt[-1], ct[-1])
    T = np.arange(-slack_s, T_end + slack_s + 1e-9, dt)
    Tc = np.clip(T, 0.0, T_end)
    TP = np.column_stack([np.interp(Tc, tt, tp[:, k]) for k in range(3)])
    CP = cp[np.clip(np.searchsorted(ct, Tc, side="right") - 1, 0, len(ct) - 1)]
    D = np.linalg.norm(TP[:, None, :] - CP[None, :, :], axis=2)             # Tello at T[i] vs Crazyflie at T[j]
    DH = np.linalg.norm(TP[:, None, :2] - CP[None, :, :2], axis=2)
    w = int(round(slack_s / dt))
    taus = np.arange(0.0, T_end + 1e-9, dt)
    d3, dh = [], []
    for tau in taus:
        i = int(round((tau + slack_s) / dt))
        lo, hi = max(0, i - w), min(len(T), i + w + 1)
        d3.append(D[lo:hi, lo:hi].min())
        dh.append(DH[lo:hi, lo:hi].min())
    d3, dh = np.array(d3), np.array(dh)
    bad = np.flatnonzero(d3 < min_sep)
    last = (bad[0] - 1) if len(bad) else len(taus) - 1                    # last index still clear in 3-D
    k = last
    while k >= 0 and dh[k] < min_sep:                                      # land with horizontal room
        k -= 1
    A, Bm = game["tello_takeoff_mark_room_m"], game["crazyflie_takeoff_mark_room_m"]
    rep = {"game_s": float(T_end), "marks_m": float(np.hypot(A[0] - Bm[0], A[1] - Bm[1])),
           "start_m": float(np.linalg.norm(tp[0] - cp[0])), "closest_planned_m": float(D.min()),
           "first_close_s": float(taus[bad[0]]) if len(bad) else None}
    t_stop = float(taus[k]) if k >= 0 else None
    if t_stop is not None:
        rep["sep_at_stop_m"], rep["hsep_at_stop_m"] = float(d3[k]), float(dh[k])
    return t_stop, rep


class Side:
    def __init__(self, name, cmd, cwd):
        self.name, self.ready, self.done, self.ok, self.path_t = name, False, False, None, None
        self.pos, self.pos_t = None, 0.0
        self.result = None
        self.proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("@@POS "):
                try:
                    self.pos, self.pos_t = [float(v) for v in line.split()[1:4]], time.monotonic()
                except ValueError:
                    pass
                continue
            if line.startswith("@@"):
                w = line[2:].split(maxsplit=1)
                tag, rest = w[0], (w[1] if len(w) > 1 else "")
                if tag == "READY":
                    self.ready = True
                elif tag == "DONE":
                    self.done, self.ok = True, rest.startswith("ok")
                    self.result = next((x for x in rest.split() if "/" in x), None)
                elif tag == "REFUSED":
                    self.done, self.ok = True, False
                out(f"[{self.name}] {tag} {rest}")
            elif line.strip():
                out(f"[{self.name}]   {line}")
        if not self.done:
            self.done, self.ok = True, False
            out(f"[{self.name}] process ended (exit {self.proc.wait()})")

    def send(self, msg):
        try:
            self.proc.stdin.write(msg + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            pass


_out_lock = threading.Lock()


def out(msg):
    with _out_lock:
        sys.stdout.write(f"\r{time.strftime('%H:%M:%S')} {msg}\r\n")
        sys.stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game", help=f"game folder name under {GAMES.relative_to(REPO)}, or a path")
    ap.add_argument("--sim", action="store_true", help="simulate both drones")
    ap.add_argument("--only", choices=("tello", "cf"), default=None,
                    help="fly ONE drone on its own (full path, nothing to keep apart from)")
    ap.add_argument("--sim-tello", action="store_true", help="simulate only the Tello")
    ap.add_argument("--sim-cf", action="store_true", help="simulate only the Crazyflie")
    ap.add_argument("--uri", default="radio://0/50/2M/E7E7E7E701", help="Crazyflie radio URI")
    ap.add_argument("--ssid", default="", help="Tello Wi-Fi to join first (optional)")
    ap.add_argument("--method", choices=("A", "B"), default="B", help="Tello player method (B: rc velocity)")
    ap.add_argument("--room", nargs=5, type=float, default=[-3, 3, -3, 3, 3.0])
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--min-sep", type=float, default=0.6, help="planned closest distance, m (ESTIMATE, see top)")
    ap.add_argument("--slack-s", type=float, default=0.5, help="timing error allowed either way, s")
    ap.add_argument("--guard-sep", type=float, default=0.35, help="live: land both if reported positions get closer")
    ap.add_argument("--max-z", type=float, default=2.0, help="highest point either drone may fly to, m (user's limit)")
    ap.add_argument("--go-delay", type=float, default=3.0, help="GO this many seconds after both are READY")
    ap.add_argument("--cfsim", type=Path, default=None)
    ap.add_argument("--yes", action="store_true", help="do not wait for Enter (tests)")
    a = ap.parse_args(argv)

    gdir = Path(a.game) if Path(a.game).is_dir() else GAMES / a.game
    game = json.loads((gdir / "game.json").read_text())
    sim_t, sim_c = a.sim or a.sim_tello, a.sim or a.sim_cf
    cfsim = a.cfsim or next((p for p in (Path.home() / "cfsim", REPO / "external" / "cfsim")
                             if (p / ".venv" / "bin" / "python").exists()), REPO / "external" / "cfsim")
    A, B = game["tello_takeoff_mark_room_m"], game["crazyflie_takeoff_mark_room_m"]
    print(f"Game {gdir.name}: {game.get('t_end_s', 0):.2f} s, outcome {game.get('outcome')}\n"
          f"  A  Tello      mark x {A[0]:+.3f}  y {A[1]:+.3f} m  path at {game['tello_height_range_m'][0]:.2f}-"
          f"{game['tello_height_range_m'][1]:.2f} m   {'SIM' if sim_t else 'REAL'}\n"
          f"  B  Crazyflie  mark x {B[0]:+.3f}  y {B[1]:+.3f} m  start {game['crazyflie_start_height_m']:.2f} m, path "
          f"{game['crazyflie_height_range_m'][0]:.2f}-{game['crazyflie_height_range_m'][1]:.2f} m   "
          f"{'SIM' if sim_c else a.uri}\n"
          "  Room frame: origin at the floor centre, both drones facing +x.\n"
          "  Keys: space / e / Esc = EMERGENCY both, l / q = land both.")
    _g, tt, tp, ct, cp = _paths(gdir)
    if a.only:                                            # one drone: the whole path, no other drone to avoid
        t_stop = None
        T_end = float(tt[-1] if a.only == "tello" else ct[-1])
    else:
        t_stop, rep = plan_stop(gdir, a.min_sep, a.slack_s)
    if not a.only:
      print(f"  No-contact plan (min {a.min_sep:.2f} m, timing slack +-{a.slack_s:.2f} s): marks {rep['marks_m']:.2f} m apart, "
          f"path starts {rep['start_m']:.2f} m, closest planned {rep['closest_planned_m']:.2f} m"
          + (f", first within {a.min_sep:.2f} m at {rep['first_close_s']:.2f} s" if rep["first_close_s"] is not None else ""))
    if not a.only and (rep["marks_m"] < a.min_sep or rep["start_m"] < a.min_sep or t_stop is None or t_stop < a.slack_s):
        print(f"REFUSED: the drones would be closer than {a.min_sep:.2f} m at takeoff or within the first "
              f"{a.slack_s:.2f} s of the path. Use another game, or lower --min-sep if you are sure.")
        return 2
    cut = t_stop if t_stop is not None else 1e9           # both (cut) paths inside the room fence and under max-z
    x0, x1, y0, y1, _h = a.room
    m = a.margin
    for nm, P in (("Tello", tp[tt <= cut + 1e-9]), ("Crazyflie", cp[ct <= cut + 1e-9])):
        if a.only and nm.lower()[:2] != a.only[:2]:
            continue
        lo, hi = P.min(0), P.max(0)
        print(f"  {nm:9} flies x {lo[0]:+.2f}..{hi[0]:+.2f}  y {lo[1]:+.2f}..{hi[1]:+.2f}  z {lo[2]:.2f}..{hi[2]:.2f} m")
        if lo[0] < x0 + m or hi[0] > x1 - m or lo[1] < y0 + m or hi[1] > y1 - m or hi[2] > a.max_z:
            print(f"REFUSED: the {nm} path leaves the fence (room {a.room}, margin {m}) or climbs above {a.max_z} m.")
            return 2
    if a.only:
        print(f"  ONLY the {'Tello' if a.only == 'tello' else 'Crazyflie'} flies: the whole {T_end:.2f} s path, then lands.")
    else:
      print(f"  Both paths stop at {t_stop:.2f} s of {rep['game_s']:.2f} s ({rep['sep_at_stop_m']:.2f} m apart, "
          f"{rep['hsep_at_stop_m']:.2f} m horizontally) and both land there.")
    if not a.yes:
        if input(("Drone on its mark" if a.only else "Both drones on their marks") +
                 ", room clear? Enter = take off, anything else = quit: ").strip():
            return 1

    cf_cmd = [str(cfsim / ".venv" / "bin" / "python"), "-m", "deploy.sync_fly", "--game", str(gdir),
              "--room", *map(str, a.room), "--margin", str(a.margin), "--end-hold-s", "0"] + \
             (["--stop-at", f"{t_stop:.3f}"] if t_stop is not None else []) + (["--sim"] if sim_c else ["--uris", a.uri, "--log-flow"])
    t_cmd = [sys.executable, str(HERE / "tello_side.py"), "--game", str(gdir), "--method", a.method] + \
            (["--stop-at", f"{t_stop:.3f}"] if t_stop is not None else []) + \
            (["--sim"] if sim_t else []) + (["--ssid", a.ssid] if a.ssid else [])
    tello = Side("TELLO", t_cmd, REPO) if a.only in (None, "tello") else None
    cf = Side("CF", cf_cmd, cfsim) if a.only in (None, "cf") else None
    sides = [s for s in (tello, cf) if s is not None]

    def both(msg):
        for s in sides:
            s.send(msg)

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd) if os.isatty(fd) else None
    if old is not None:
        tty.setcbreak(fd)
    go_sent = False
    stopped = None
    closest = None
    try:
        while not all(s.done for s in sides):
            if old is not None and select.select([sys.stdin], [], [], 0.02)[0]:
                k = sys.stdin.read(1)
                if k in (" ", "e", "E", "\x1b"):
                    stopped = "EMERGENCY"
                    both("ESTOP")
                    out("EMERGENCY: motors off on both")
                elif k in ("l", "L", "q", "Q") and stopped is None:
                    stopped = "land"
                    both("LAND")
                    out("landing both")
            elif old is None:
                time.sleep(0.02)
            if stopped is None and any(s.done and not s.ok for s in sides):     # one failed: land the other
                stopped = "a side failed"
                both("LAND")
                out("one side stopped early: landing the other")
            now = time.monotonic()
            if stopped is None and len(sides) == 2 and all(s.pos is not None and now - s.pos_t < 0.5 for s in sides):
                d = sum((p - q) ** 2 for p, q in zip(tello.pos, cf.pos)) ** 0.5
                closest = d if closest is None else min(closest, d)
                if d < a.guard_sep:
                    stopped = "too close"
                    both("LAND")
                    out(f"TOO CLOSE: reported positions {d:.2f} m apart (< {a.guard_sep:.2f}): landing both")
            if not go_sent and stopped is None and all(s.ready for s in sides):
                t_go = time.time() + a.go_delay
                both(f"GO {t_go:.6f}")
                go_sent = True
                out(f"both READY: paths start in {a.go_delay:.1f} s")
    except KeyboardInterrupt:
        both("ESTOP")
        out("Ctrl-C: EMERGENCY on both")
    finally:
        if old is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        for s in sides:
            try:
                s.proc.stdin.close()
            except Exception:
                pass
        for s in sides:
            try:
                s.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                s.proc.kill()
    print("\n".join(f"{s.name}: {'OK' if s.ok else 'NOT OK'}" for s in sides))
    if closest is not None:
        print(f"Closest reported distance in flight: {closest:.2f} m (planned minimum {a.min_sep:.2f} m)")
    if tello and cf and cf.result and tello.result:                         # two-drone replay for cfsim's viz/replay.html
        cf_dir = Path(cf.result) if Path(cf.result).is_absolute() else cfsim / cf.result
        r = subprocess.run([str(cfsim / ".venv" / "bin" / "python"), "-m", "viz.stage_replay", "--cf", str(cf_dir),
                            "--tello", tello.result + ".stage.json"], cwd=cfsim, capture_output=True, text=True)
        print((r.stdout + r.stderr).strip()[-600:])
        if r.returncode == 0:
            nm = r.stdout.split()[1].rstrip(":")
            print(f"Watch it: http://127.0.0.1:8768/replay.html?r={nm}   (serve: cd {cfsim} && python3 -m http.server "
                  "8768 --bind 127.0.0.1 --directory viz)")
    return 0 if all(s.ok for s in sides) else 1


if __name__ == "__main__":
    raise SystemExit(main())
