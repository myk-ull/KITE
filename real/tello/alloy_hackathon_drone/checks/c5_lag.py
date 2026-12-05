"""C5. Time from a movement command to the first motion."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser, load
from log import FlightLog
from player import Control, _arm, _connect, _keys, _land, _require_ok
from tello_lib import WifiError
from tello_lib.flyer import STICK_PERIOD_S
from track import PlanState, Publisher


def main(argv: list[str] | None = None) -> int:
    parser = link_parser("Send one go and time the first motion. Record a video of the Tello and this screen.")
    parser.add_argument("--cm", type=int, required=True)
    parser.add_argument("--speed", type=int, required=True, help="SDK go speed, 10–100 cm/s. You choose it.")
    args = parser.parse_args(argv)
    if args.cm < -500 or args.cm > 500 or -20 <= args.cm <= 20:
        print("SDK go distance is -500..500 cm, and not inside -20..20 when y and z are also inside that box.")
        return 1
    if not 10 <= args.speed <= 100:
        print("SDK go speed is 10–100 cm/s.")
        return 1
    setup = load(args.config)
    command = f"go {args.cm} 0 0 {args.speed}"
    if not args.fly:
        print(f"Pass --fly to send {command}. Film the Tello and the laptop together.")
        return 0
    log = FlightLog("C5")
    flyer = None
    publisher = None
    control = Control()
    try:
        log.header(check="C5", config=setup.public(), command=command)
        flyer = _connect(args.ssid, log)
        publisher = Publisher(flyer, setup, log, PlanState())
        publisher.start()
        threading.Thread(target=_keys, args=(control, flyer.host), daemon=True).start()
        _arm()
        flyer.takeoff()
        before = _speeds(flyer)
        found: dict[str, float] = {}
        stop = threading.Event()

        def watch() -> None:
            while not stop.is_set():
                arrived, _raw, fields = flyer.latest_state()
                if arrived is not None and "t" not in found and _changed(before, fields):
                    found["t"] = arrived
                time.sleep(STICK_PERIOD_S)

        threading.Thread(target=watch, daemon=True).start()
        sent = time.monotonic()
        _require_ok(flyer, command)
        stop.set()
        delay = None if "t" not in found else found["t"] - sent
        print(f"Command sent at monotonic {sent:.3f} s.")
        print(f"First state-speed change after {delay} s.")
        print("The video is the lag to use. Write that lag in room.json as command_lag_s.")
        log.event("c5", command=command, sent=sent, state_change_s=delay)
        if flyer.state().flying and not control.emergency.is_set():
            _land(flyer, log, "c5")
        print("Write the lag in README, section C5.")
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


def _speeds(flyer) -> dict[str, float]:
    _arrived, _raw, fields = flyer.latest_state()
    values = {}
    for name in ("vgx", "vgy", "vgz"):
        try:
            values[name] = float(fields.get(name, 0))
        except (TypeError, ValueError):
            values[name] = 0.0
    return values


def _changed(before: dict[str, float], fields: dict) -> bool:
    for name, previous in before.items():
        try:
            if float(fields.get(name, previous)) != previous:
                return True
        except (TypeError, ValueError):
            continue
    return False


if __name__ == "__main__":
    raise SystemExit(main())
