"""C4. Move +x, +y, +z with go, and turn with cw. Record the room direction."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser, load
from log import FlightLog
from player import Control, _arm, _connect, _keys, _land, _require_ok
from tello_lib import WifiError
from track import PlanState, Publisher

# SDK go box and dead zone, handoff 10.10. SDK cw is 1–360 degrees.
_GO_LIMIT_CM = 500
_GO_DEAD_CM = 20


def main(argv: list[str] | None = None) -> int:
    parser = link_parser("Send one go or cw and record the room direction.")
    parser.add_argument("--axis", required=True, choices=("x", "y", "z", "cw", "frame"))
    parser.add_argument("--cm", type=int, help="Distance for go, in centimetres. You choose it inside the SDK range.")
    parser.add_argument("--degrees", type=int, help="cw angle. You choose it. 1–360 is the SDK range.")
    parser.add_argument("--speed", type=int, help="go speed in cm/s. SDK range is 10–100. You choose it.")
    args = parser.parse_args(argv)
    command = _command(args.axis, args.cm, args.degrees, args.speed)
    if isinstance(command, str) and command.startswith("use "):
        print(command)
        return 1
    setup = load(args.config)
    if not args.fly:
        print(f"Pass --fly to send: {command}")
        print("For --axis frame, the turn is large enough that the nose is no longer on the takeoff arrow.")
        return 0
    log = FlightLog("C4")
    flyer = None
    publisher = None
    control = Control()
    try:
        log.header(check="C4", config=setup.public(), axis=args.axis, command=command)
        flyer = _connect(args.ssid, log)
        publisher = Publisher(flyer, setup, log, PlanState())
        publisher.start()
        import threading

        threading.Thread(target=_keys, args=(control, flyer.host), daemon=True).start()
        _arm()
        flyer.takeoff()
        assert isinstance(command, str)
        _require_ok(flyer, command)
        if args.axis == "frame":
            follow = f"go {args.cm} 0 0 {args.speed}"
            print("The nose has turned. The next go is +x in the command frame.")
            input("Press Enter to send go +x. ")
            _require_ok(flyer, follow)
        if flyer.state().flying and not control.emergency.is_set():
            _land(flyer, log, "c4")
        if args.axis == "cw":
            seen = input("From above, did cw turn left or right? ").strip()
        elif args.axis == "frame":
            seen = input("Did go +x follow the nose (body) or the takeoff arrow (takeoff)? ").strip()
        else:
            seen = input("Room direction of the motion (+x, -x, +y, -y, +z, -z): ").strip()
        log.event("c4", axis=args.axis, command=command, observed=seen)
        print("Write the axis map in room.json. Write the conversion in README, section C4.")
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


def _command(axis: str, centimetres: int | None, degrees: int | None, speed: int | None) -> str:
    if axis == "cw":
        if degrees is None or not 1 <= degrees <= 360:
            return "use --degrees between 1 and 360 (SDK cw)."
        return f"cw {degrees}"
    if centimetres is None:
        return "use --cm. SDK go is -500..500, and x y z cannot all lie inside -20..20."
    if centimetres < -_GO_LIMIT_CM or centimetres > _GO_LIMIT_CM or -_GO_DEAD_CM <= centimetres <= _GO_DEAD_CM:
        return "use --cm outside -20..20 and inside -500..500 (SDK go)."
    if speed is None or not 10 <= speed <= 100:
        return "use --speed between 10 and 100 cm/s (SDK go)."
    if axis == "frame":
        if degrees is None or not 1 <= degrees <= 360:
            return "use --degrees between 1 and 360 for the frame check."
        return f"cw {degrees}"
    parts = {"x": centimetres, "y": 0, "z": 0}
    if axis == "y":
        parts = {"x": 0, "y": centimetres, "z": 0}
    elif axis == "z":
        parts = {"x": 0, "y": 0, "z": centimetres}
    return f"go {parts['x']} {parts['y']} {parts['z']} {speed}"


if __name__ == "__main__":
    raise SystemExit(main())
