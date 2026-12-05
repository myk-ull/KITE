"""Fly a runtime/ policy on 1-2 Crazyflies (or the simulated twin) with the safety layer always on.

    # simulator, 2 drones, real-time pacing, expert then the trained student
    .venv/bin/python -m deploy.fly --sim --policy expert --targets step
    .venv/bin/python -m deploy.fly --sim --policy models/fly/student.npz --targets step
    # hardware (after deploy.preflight passed), 4 x 4 m room, drones 1.2 m apart facing +x
    .venv/bin/python -m deploy.fly --uris radio://0/80/2M/E7E7E7E701 radio://0/80/2M/E7E7E7E702 \\
        --room -2 2 -2 2 2.5 --margin 0.5 --takeoff-xy 0 -0.6 0 0.6 --policy expert --targets hover --height 0.3

Kill switch: SPACE / ESC / q / ENTER (or Ctrl-C) = emergency stop of ALL drones (motors off, reboot needed).
Land key: l = gentle landing of ALL airborne drones (HL land; the motors keep running until they are down).
Safety (geofence, tilt, stale telemetry, backlog, battery, NaN action, max time, separation, link loss) cannot be
disabled; only the room geometry and the takeoff positions are configurable. Each takeoff point must be >= 0.3 m
inside its own fence (room minus --margin), else the command refuses before connecting.

``--dry-run`` connects, runs preflight, resets the estimator and prints x y z vx vy roll pitch yaw (the runbook's
sign check) twice a second for --dry-run-s seconds, then logs it. It sends no motor command at all, does not touch
the terminal mode, closes the links, and exits non-zero if preflight, the Kalman convergence or the geometry/policy
checks failed.

The policy's training metadata (firmware, cmd_hz) must match this flight (--rate, preflight firmware tag);
``--allow-metadata-mismatch`` flies anyway and logs that decision.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from . import targets as tg
from .runner import FlightRunner, PreflightError
from .safety import KeyboardKillSwitch, KillSwitch, RoomConfig



URI_RE = re.compile(r"radio://\d+/\d+/(250K|1M|2M)/[0-9A-Fa-f]{10}")

def load_policy(spec: str, n: int, rate_hz: float):
    if spec == "expert":
        from runtime.expert import PositionExpert
        p = PositionExpert(n, hz=rate_hz)
        p.path = "runtime.expert.PositionExpert"
        return p
    if not Path(spec).exists():
        raise FileNotFoundError(f"--policy {spec!r}: no such file (give 'expert' or a .npz exported by train/bc.py)")
    from runtime.mlp import MLPPolicy
    p = MLPPolicy.load(spec, n)
    p.path = str(Path(spec).resolve())
    return p


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--uris", nargs="+", help="cflib URIs, one per drone")
    src.add_argument("--sim", action="store_true", help="fly the cfsim twin through sim_link")
    ap.add_argument("--n", type=int, default=2, help="number of sim drones (--sim)")
    ap.add_argument("--policy", default="expert", help="'expert' or a path to an MLP .npz")
    ap.add_argument("--targets", default="hover", help=f"preset {tg.PRESETS} or a JSON file")
    ap.add_argument("--height", type=float, default=1.0, help="hover height of the presets [m] (default 1.0: above the Flow deck's blind zone)")
    ap.add_argument("--takeoff", choices=("hl", "policy"), default="hl",
                    help="hl: firmware takeoff then handover (default); policy: the policy takes off from the floor")
    # fast takeoff / landing by default (2026-12-05 real flights): the Flow deck cannot see drift low over a
    # plain or patterned floor, so spend as little time as possible below ~0.6 m
    ap.add_argument("--takeoff-height", type=float, default=0.9)
    ap.add_argument("--takeoff-duration", type=float, default=1.8)
    ap.add_argument("--land-duration", type=float, default=2.5,
                    help="HL landing duration [s] (default 2.5; 0 = height / 0.25 m/s, clamped to 2-8 s); "
                         "shorter = less time low over a floor the Flow deck cannot track")
    ap.add_argument("--land-cutoff", type=float, default=0.08,
                    help="HL-land to this height [m] (0.03-0.15), then motors off: skips the ground-effect "
                         "slide in the last few cm (default 0.08; 0 = land all the way to the floor)")
    ap.add_argument("--flight-time", type=float, default=12.0, help="policy phase duration [s]")
    ap.add_argument("--rate", type=float, default=100.0, help="control rate [Hz]; must equal the policy's cmd_hz")
    ap.add_argument("--allow-metadata-mismatch", action="store_true",
                    help="fly a policy whose training metadata is missing or does not match --rate / firmware")
    ap.add_argument("--room", nargs=5, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "HEIGHT"),
                    default=None, help="room box in the room frame [m] (REQUIRED on hardware; sim default 6x6x3)")
    ap.add_argument("--margin", type=float, default=1.5,
                    help="geofence margin inside the walls [m] (>= 0.5); each takeoff point needs margin + 0.3 m "
                         "to every wall (4 x 4 m room: use 0.5)")
    ap.add_argument("--takeoff-xy", nargs="+", type=float, default=None,
                    help="takeoff x y of each drone in the room frame (drones face +x)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="flights")
    ap.add_argument("--fallback", choices=("expert", "none"), default="expert")
    ap.add_argument("--dry-run", action="store_true", help="no motor commands; preflight + telemetry only")
    ap.add_argument("--dry-run-s", type=float, default=5.0)
    ap.add_argument("--fast", action="store_true", help="--sim: as fast as possible instead of real time")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-keyboard", action="store_true", help="no keyboard kill switch (Ctrl-C still kills)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--log-flow", action="store_true",
                    help="hardware: also record the Flow deck's readings (motion.squal/shutter/deltaX/deltaY, "
                         "range.zrange) in flight.npz tel{i}_extra; one extra downlink packet per sample")
    return ap


def _refuse(msg) -> int:
    print(f"REFUSING TO FLY: {msg}", file=sys.stderr, flush=True)
    return 2


FLOW_LOG_VARS = (("motion.squal", "uint8_t"), ("motion.shutter", "uint16_t"), ("motion.deltaX", "int16_t"),
                 ("motion.deltaY", "int16_t"), ("range.zrange", "uint16_t"))


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.margin < 0.5:
        raise SystemExit("--margin must be >= 0.5 m")
    if not a.sim:
        if a.takeoff_xy is None:
            raise SystemExit("--takeoff-xy is required on hardware (measure where each drone stands)")
        if a.room is None:
            raise SystemExit("--room XMIN XMAX YMIN YMAX HEIGHT is required on hardware (the geofence is built "
                             "from it; there is no safe default room)")
    links, kill = [], None
    try:
        n = a.n if a.sim else len(a.uris)
        try:
            policy = load_policy(a.policy, n, a.rate)
            sched = tg.load(a.targets, a.height, n)
        except Exception as e:                       # bad model path / model file / targets: nothing sent yet
            return _refuse(f"{type(e).__name__}: {e}")
        try:
            if a.sim:
                from .sim_link import SimWorld
                world = SimWorld(n_drones=n, seed=a.seed, pacing="fast" if a.fast else "realtime",
                                 cmd_hz=int(round(a.rate)))
                links, clock = world.links, world.clock
                takeoff_xy = world.takeoff_xy()
            else:
                bad = [u for u in a.uris if not URI_RE.fullmatch(u)]
                if bad:                              # checked before cflib is touched (no USB scan)
                    raise ValueError(f"not a Crazyradio URI: {' '.join(bad)} (expected e.g. radio://0/80/2M/E7E7E7E701)")
                from .cflib_link import CflibLink, init_drivers
                init_drivers()
                extra = FLOW_LOG_VARS if a.log_flow else ()
                links = [CflibLink(u, name=f"cf{i}", extra_log_vars=extra) for i, u in enumerate(a.uris)]
                clock = links[0].clock
                for L in links[1:]:
                    L.clock = clock
        except Exception as e:
            return _refuse(f"could not set up the links: {type(e).__name__}: {e}")
        if a.takeoff_xy is not None:
            if len(a.takeoff_xy) != 2 * n:
                raise SystemExit(f"--takeoff-xy needs {2 * n} numbers")
            takeoff_xy = np.asarray(a.takeoff_xy, float).reshape(n, 2)
        room = RoomConfig(margin_xy=a.margin) if a.room is None else RoomConfig(
            x=(a.room[0], a.room[1]), y=(a.room[2], a.room[3]), height=a.room[4], margin_xy=a.margin)
        name = a.name or ("dryrun" if a.dry_run else f"{'sim_' if a.sim else ''}{Path(a.policy).stem}_{a.targets}")
        kill = (KillSwitch() if (a.dry_run or a.no_keyboard or (a.sim and a.fast)) else KeyboardKillSwitch())
        kw = dict(rate_hz=a.rate, room=room, takeoff_xy=takeoff_xy, clock=clock, name=name, out_dir=a.out,
                  takeoff=a.takeoff, takeoff_height=a.takeoff_height, takeoff_duration=a.takeoff_duration, land_duration=a.land_duration or None, land_cutoff=a.land_cutoff or None,
                  flight_time_s=a.flight_time, fallback=None if a.fallback == "none" else "expert",
                  kill_switch=kill, verbose=not a.quiet, allow_metadata_mismatch=a.allow_metadata_mismatch,
                  metadata={"argv": list(sys.argv if argv is None else argv), "dry_run": a.dry_run})
        try:
            runner = FlightRunner(links, policy, sched, **kw)
        except ValueError as e:                          # e.g. the margin leaves no fence at all
            return _refuse(str(e))
        if a.dry_run:
            return dry_run(runner, a.dry_run_s)
        if not a.quiet:
            print(f"flying {n} drone(s) with {a.policy}, targets {a.targets}; fence lo "
                  f"{np.round(runner.safety.fence_lo, 2).tolist()} hi {np.round(runner.safety.fence_hi, 2).tolist()}")
            print("KILL SWITCH: space / esc / q / enter, or Ctrl-C", flush=True)
        try:
            res = runner.run()
        except PreflightError as e:
            return _refuse(e)
        print(summary(res))
        return 0 if res.ok else 1
    finally:
        if kill is not None:
            kill.close()
        for L in links:
            try:
                L.close()
            except Exception:
                pass


def summary(res) -> str:
    s = res.stats
    lines = [f"flight {'OK' if res.ok else 'NOT OK'} -> {res.dir}", f"  final phase: {res.final_phase}"]
    for e in res.events:
        if e["kind"] != "info":
            lines.append(f"  EVENT t={e['t']:.2f} drone {e['drone']} {e['kind']} -> {e['action']}: {e['reason']}")
    if s:
        f = lambda d, k="p95": "n/a" if not d or d.get(k) is None else f"{d[k] * 1e3:.2f} ms"   # noqa: E731
        lines.append(f"  loop lateness p50 {f(s['lateness_s'], 'p50')} p99 {f(s['lateness_s'], 'p99')} max "
                     f"{f(s['lateness_s'], 'p100')}; overruns {s['overruns']}; policy p99 {f(s['policy_dt_s'], 'p99')}")
        lines.append(f"  telemetry age at act p50 {f(s['telemetry_age_s_policy'], 'p50')} p95 "
                     f"{f(s['telemetry_age_s_policy'])}; sample age p50 {f(s['sample_age_s_policy'], 'p50')} p95 "
                     f"{f(s['sample_age_s_policy'])}; longest blocked send {f(s.get('send_busy_s'), 'p100')}")
    return "\n".join(lines)


STATE_FMT = "{name} x={x:+.3f} y={y:+.3f} z={z:+.3f} vx={vx:+.2f} vy={vy:+.2f} roll={roll:+6.1f} " \
            "pitch={pitch:+6.1f} yaw={yaw:+6.1f} vbat={vbat:.2f} age={age:.0f}ms"


def state_line(name, log, age_s) -> str:
    """One dry-run line: the quantities of the runbook's sign check (§2.6). pitch is stateEstimate.pitch (legacy
    sign: nose up > 0)."""
    return STATE_FMT.format(name=name, x=log[0], y=log[1], z=log[2], vx=log[3], vy=log[4], roll=log[6],
                            pitch=log[7], yaw=log[8], vbat=log[12], age=age_s * 1e3)


def dry_run(runner: FlightRunner, seconds: float, period: float = 0.5) -> int:
    """Geometry + policy-metadata checks, connect, preflight, estimator reset, then print the state at 2 Hz. No
    setpoint, no HL command is ever sent. Exit 0 only if everything passed. The caller closes links/kill switch."""
    import datetime
    import json
    from .preflight import format_report
    from .runner import _jsonify
    links, clock = runner.links, runner.clock
    ok = True
    problems = runner.static_checks()
    for p in problems:
        print(f"WOULD REFUSE TO FLY: {p}", flush=True)
    ok &= not problems
    for L in links:
        try:
            L.connect()
        except Exception as e:
            print(f"REFUSING TO FLY: could not connect to {L.name} ({L.uri}): {e!r}", file=sys.stderr, flush=True)
            return 2
    pre = []
    for L in links:
        r = L.preflight(expect_firmware=runner.expect_firmware)
        print(format_report(L.name, L.uri, r), flush=True)
        pre.append({"name": L.name, "uri": L.uri, **r})
        ok &= r["ok"]
    conv = []
    for L in links:
        c = bool(L.reset_estimator())
        conv.append(c)
        print(f"{L.name}: Kalman reset converged = {c}" + ("" if c else "  <- DO NOT FLY: estimator not converged "
                                                                         "(flow deck? textured floor? keep it still)"),
              flush=True)
    ok &= all(conv)
    print("sign check: slide +x -> x up; slide left -> y up; right side down -> roll > 0; nose up -> pitch > 0; "
          "turn CCW (from above) -> yaw up", flush=True)
    t_end = clock.now() + seconds
    lines = 0
    while clock.now() < t_end - 1e-9:
        clock.sleep_until(min(t_end, clock.now() + period))
        print("  ".join(state_line(L.name, lg, age) for L, (lg, _, age) in ((L, L.latest()) for L in links)),
              flush=True)
        lines += 1
    d = Path(runner.out_dir) / f"{datetime.datetime.now():%Y%m%d-%H%M%S}_dryrun"
    k = 1
    while d.exists():
        k += 1
        d = Path(runner.out_dir) / f"{datetime.datetime.now():%Y%m%d-%H%M%S}_dryrun_{k}"
    d.mkdir(parents=True)
    arr = {}
    for i, L in enumerate(links):
        S = L.drain_samples()
        arr[f"tel{i}_t_rx"] = np.array([s.t_rx for s in S])
        arr[f"tel{i}_t_fw"] = np.array([s.t_fw for s in S])
        arr[f"tel{i}_log"] = np.array([s.log for s in S]).reshape(-1, 13)
    np.savez_compressed(d / "flight.npz", **arr)
    (d / "meta.json").write_text(json.dumps(_jsonify({
        "dry_run": True, "ok": ok, "preflight_ok": all(p["ok"] for p in pre), "kalman_converged": conv,
        "problems": problems, "preflight": pre, "links": [L.uri for L in links],
        "policy_metadata": runner.policy_meta_record, "firmware_expected": runner.expect_firmware,
        "fence_lo": runner.safety.fence_lo, "fence_hi": runner.safety.fence_hi, **runner.metadata}), indent=1))
    print(f"dry run log -> {d}; {'ALL CHECKS PASSED' if ok else 'CHECKS FAILED -- do not fly'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
