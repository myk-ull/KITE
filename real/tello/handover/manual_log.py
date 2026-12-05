"""Run the existing manual Tello UI with an exclusive per-session flight log."""

import argparse
import sys
import threading
import time
from pathlib import Path

from .flight_log import FlightLog


class ManualCapture:
    """Serialize SDK and receiver events. Report storage failure outside SDK threads."""

    def __init__(self, log):
        self.log = log
        self.lock = threading.Lock()
        self.error = None
        self.closed = False

    def record(self, kind, payload, t=None):
        stamp = time.monotonic() if t is None else t
        with self.lock:
            if self.closed or self.error is not None:
                return
            try:
                self.log.write(kind, stamp, payload)
            except (OSError, ValueError, TypeError) as exc:
                self.error = exc
                print(f"Tello flight recording stopped: {exc}", file=sys.stderr, flush=True)

    def close(self):
        with self.lock:
            self.closed = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from real.tello.tello_drone.fly import FlyWindow

    with FlightLog(args.output) as log:
        capture = ManualCapture(log)
        try:
            FlyWindow(flight_log=capture).run()
        finally:
            capture.close()
    if capture.error is not None:
        parser.exit(1, f"Incomplete recording: {capture.error}\n")


if __name__ == "__main__":
    main()
