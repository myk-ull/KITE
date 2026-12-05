"""Minimal takeoff → short hover → land.

1. Power on the Tello and join its Wi-Fi (or pass --ssid).
2. In VS Code: Run Python File, or:
   python examples/fly_basic.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tello_lib import TelloFlyer, WifiError, join_tello, tello_networks


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple Tello takeoff / land demo.")
    parser.add_argument("--ssid", default="", help="Optional TELLO-... Wi-Fi name to join first.")
    parser.add_argument("--hover", type=float, default=2.0, help="Seconds to hover after takeoff.")
    parser.add_argument("--no-stream", action="store_true", help="Skip camera stream on connect.")
    args = parser.parse_args()

    if args.ssid:
        print(f"Joining {args.ssid} ...")
        try:
            join_tello(args.ssid)
        except WifiError as ex:
            print(f"Wi-Fi failed: {ex}")
            return 1
    else:
        found = tello_networks()
        if found:
            print("Visible Tello networks:", ", ".join(found))
        print("Using the current Wi-Fi (must already be on TELLO-...).")

    flyer = TelloFlyer(stream_on_connect=not args.no_stream)
    try:
        flyer.connect()
        print(flyer.state().message, "battery=", flyer.state().battery)
        flyer.takeoff()
        print("Airborne. Hovering", args.hover, "s")
        flyer.hover()
        time.sleep(max(0.5, args.hover))
        flyer.land()
        flyer.wait_until_landed()
        print("Done.")
        return 0
    except Exception as ex:
        print(f"Flight failed: {ex}")
        try:
            flyer.emergency()
        except Exception:
            pass
        return 1
    finally:
        flyer.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
