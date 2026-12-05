"""C2. Hover 30 s at 1.3 m and record drift and battery use."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser, load
from log import FlightLog
from player import Control, _arm, _connect, _keys, _land, _up_to
from tello_lib import WifiError
from tello_lib.flyer import STICK_PERIOD_S
from track import PlanState, Publisher

_SECONDS = 30.0  # check C2
_TARGET_CM = 130  # 1.3 m, P2


def main(argv: list[str] | None = None) -> int:
    args = link_parser("Hover at 1.3 m for 30 s.").parse_args(argv)
    setup = load(args.config)
    if not args.fly:
        print("Pass --fly to take off, climb to 1.3 m, and hover for 30 s over the mat.")
        return 0
    log = FlightLog("C2")
    flyer = None
    publisher = None
    control = Control()
    try:
        log.header(check="C2", config=setup.public())
        flyer = _connect(args.ssid, log)
        control.host = flyer.host
        publisher = Publisher(flyer, setup, log, PlanState())
        publisher.start()
        import threading

        threading.Thread(target=_keys, args=(control, flyer.host), daemon=True).start()
        _arm()
        flyer.takeoff()
        _up_to(flyer, _TARGET_CM, log)
        start = _battery(flyer)
        began = time.monotonic()
        while time.monotonic() - began < _SECONDS:
            if control.emergency.is_set() or control.land.is_set():
                break
            time.sleep(STICK_PERIOD_S)
        elapsed = time.monotonic() - began
        end = _battery(flyer)
        if flyer.state().flying and not control.emergency.is_set():
            _land(flyer, log, "c2")
        per_minute = None
        if start is not None and end is not None and elapsed > 0:
            per_minute = (start - end) * (60.0 / elapsed)
        print(f"Battery start {start}%  end {end}%  seconds {elapsed:.1f}")
        print(f"Percent used each minute: {per_minute}")
        print("Measure the drift in x, y, and z with the tape, in metres.")
        drift = input("Drift x y z metres (or leave empty): ").strip()
        log.event("c2", battery_start=start, battery_end=end, seconds=elapsed, per_minute=per_minute, drift=drift)
        print("Set low_battery_pct and low_battery_reason in room.json from this hover.")
        print("Write the drift and the battery use in README, section C2.")
        return 0
    except (WifiError, RuntimeError, Exception) as ex:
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


def _battery(flyer) -> float | None:
    _arrived, _raw, fields = flyer.latest_state()
    value = fields.get("bat")
    return None if value is None else float(value)


if __name__ == "__main__":
    raise SystemExit(main())
