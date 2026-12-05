"""Show how a later policy project plugs into TelloFlyer.

Replace ``dummy_policy`` with your real predict(state, frame) → (vx, vy, vz).
Does not load a neural network; only demonstrates the control loop hook.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tello_lib import DroneState, TelloFlyer, join_tello


def dummy_policy(state: DroneState, frame) -> tuple[float, float, float]:
    """Return body speeds in m/s: right, forward, up.

    Example: gentle forward creep while airborne. A real policy would use
    ``frame`` / observation features here.
    """
    _ = frame
    if state.battery is not None and state.battery < 15:
        return (0.0, 0.0, 0.0)
    return (0.0, 0.15, 0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Policy-style velocity loop stub.")
    parser.add_argument("--ssid", default="")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--hz", type=float, default=10.0)
    args = parser.parse_args()

    if args.ssid:
        join_tello(args.ssid)

    with TelloFlyer(stream_on_connect=True) as flyer:
        flyer.connect()
        flyer.takeoff()
        time.sleep(0.5)
        flyer.run_control_loop(
            dummy_policy,
            hz=args.hz,
            duration_s=args.seconds,
            use_velocity=True,
        )
        flyer.land()
        flyer.wait_until_landed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
