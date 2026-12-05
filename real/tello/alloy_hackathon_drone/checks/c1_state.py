"""C1. Record the state stream for 60 s on the ground."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser, load
from log import FlightLog
from player import _connect
from tello_lib import WifiError
from track import PlanState, Publisher

_SECONDS = 60.0  # check C1


def main(argv: list[str] | None = None) -> int:
    parser = link_parser("Record the Tello state stream on the ground.")
    args = parser.parse_args(argv)
    setup = load(args.config)
    if not args.fly:
        print("Put the Tello on the ground and join its Wi-Fi. Pass --fly to record 60 s.")
        return 0
    log = FlightLog("C1")
    flyer = None
    publisher = None
    try:
        log.header(check="C1", config=setup.public())
        flyer = _connect(args.ssid, log)
        publisher = Publisher(flyer, setup, log, PlanState())
        publisher.start()
        time.sleep(_SECONDS)
        _report(log)
        return 0
    except WifiError as ex:
        print(ex)
        return 1
    finally:
        if publisher is not None:
            publisher.stop()
        if flyer is not None:
            flyer.shutdown()
        log.close()
        print(f"Log {log.path}")


def _report(log: FlightLog) -> None:
    times = log.state_times
    count = len(times)
    if count >= 2 and times[-1] > times[0]:
        rate = (count - 1) / (times[-1] - times[0])
    else:
        rate = 0.0
    example = log.state_examples[0] if log.state_examples else {}
    print(f"Packets {count} in {_SECONDS:.0f} s. Rate {rate:.2f} packets each second.")
    print("Fields:", ", ".join(example) if example else "none")
    print("Example:", example)
    log.event("c1", packets=count, seconds=_SECONDS, rate_hz=rate, fields=list(example), example=example)
    print("Write this rate in README, section C1. Set stale_link_s in room.json from it.")


if __name__ == "__main__":
    raise SystemExit(main())
