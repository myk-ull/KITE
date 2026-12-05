"""C3. One constant rc forward command. Compare the tape with the integrated vgx."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser, load
from log import FlightLog
from player import Control, _arm, _connect, _keys, _land
from tello_lib import WifiError
from tello_lib.flyer import STICK_PERIOD_S
from track import PlanState, Publisher


def main(argv: list[str] | None = None) -> int:
    parser = link_parser("Send one constant rc forward command and measure the tape.")
    parser.add_argument("--stick", type=int, required=True, help="Forward stick, -100..100. You choose it.")
    parser.add_argument("--seconds", type=float, required=True, help="How long to hold that stick. You choose it.")
    args = parser.parse_args(argv)
    if not -100 <= args.stick <= 100:
        print("The SDK rc range is -100..100.")
        return 1
    if args.seconds <= 0:
        print("Pass a positive --seconds.")
        return 1
    setup = load(args.config)
    if not args.fly:
        print("Pass --fly after you choose --stick and --seconds.")
        return 0
    log = FlightLog("C3")
    flyer = None
    publisher = None
    control = Control()
    try:
        log.header(check="C3", config=setup.public(), stick=args.stick, seconds=args.seconds)
        flyer = _connect(args.ssid, log)
        publisher = Publisher(flyer, setup, log, PlanState())
        publisher.start()
        import threading

        threading.Thread(target=_keys, args=(control, flyer.host), daemon=True).start()
        _arm()
        flyer.takeoff()
        flyer.set_rc(0, args.stick, 0, 0)
        packets: list[tuple[float, dict]] = []
        began = time.monotonic()
        while time.monotonic() - began < args.seconds:
            if control.emergency.is_set() or control.land.is_set():
                break
            arrived, _raw, fields = flyer.latest_state()
            if arrived is not None:
                packets.append((arrived, dict(fields)))
            time.sleep(STICK_PERIOD_S)
        flyer.hover()
        if flyer.state().flying and not control.emergency.is_set():
            _land(flyer, log, "c3")
        integrals = _integrate(packets)
        print(f"Integrated state over the command: {integrals}")
        print("Measure the distance on the tape, in metres, along the direction the Tello moved.")
        tape = input("Tape distance in metres: ").strip()
        direction = input("Room direction (+x, -x, +y, -y, +z, -z): ").strip()
        scale = None
        try:
            tape_m = float(tape)
            forward = integrals.get("vgx")
            if tape_m and forward is not None:
                scale = forward / tape_m
        except ValueError:
            tape_m = None
        print(f"vgx integral / tape metres = {scale}")
        print("If that integral matches the tape, vgx_units_per_m is that number.")
        print("rc_m_per_s_per_stick = tape metres / seconds / stick.")
        if tape_m and args.seconds and args.stick:
            print(f"From this one command: {tape_m / args.seconds / args.stick:.6f} m/s per stick.")
        log.event("c3", integrals=integrals, tape_m=tape, direction=direction, vgx_units_per_m=scale, stick=args.stick)
        print("Write the unit, the scale, and the room direction in README, section C3.")
        return 0
    except (WifiError, Exception) as ex:
        print(ex)
        return 1
    finally:
        control.done.set()
        if publisher is not None:
            publisher.stop()
        if flyer is not None:
            flyer.shutdown()
        log.close()
        print(f"Log {log.path}")


def _integrate(packets: list[tuple[float, dict]]) -> dict[str, float]:
    totals = {"vgx": 0.0, "vgy": 0.0, "vgz": 0.0}
    previous: tuple[float, dict] | None = None
    for arrived, fields in packets:
        if previous is None or arrived <= previous[0]:
            previous = (arrived, fields)
            continue
        dt = arrived - previous[0]
        for name in totals:
            try:
                totals[name] += float(previous[1].get(name, 0)) * dt
            except (TypeError, ValueError):
                pass
        previous = (arrived, fields)
    return totals


if __name__ == "__main__":
    raise SystemExit(main())
