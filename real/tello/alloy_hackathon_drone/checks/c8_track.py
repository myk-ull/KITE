"""C8. Publish TelloTrack during a path, then stop every command while hovering."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser
from player import main as play


def main(argv: list[str] | None = None) -> int:
    parser = link_parser("Plot TelloTrack, then stop commands and record what the Tello does.")
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--method", choices=("A", "B"), default="A")
    parser.add_argument("--silence-only", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    if args.silence_only:
        forwarded = ["--silence-only", "--check", "C8"]
    elif args.trajectory is not None:
        forwarded = [
            "--trajectory",
            str(args.trajectory),
            "--method",
            args.method,
            "--check",
            "C8",
            "--then-silence",
        ]
    else:
        print("Pass --trajectory to fly a path and then stop commands, or pass --silence-only.")
        return 1
    if args.config:
        forwarded.extend(["--config", str(args.config)])
    if args.ssid:
        forwarded.extend(["--ssid", args.ssid])
    if args.fly:
        forwarded.append("--fly")
    if args.plot:
        forwarded.append("--plot")
    code = play(forwarded)
    if args.fly:
        print("Write the plan-to-motion lag and the command-loss behaviour in README, section C8.")
        print("Put the lag in room.json as command_lag_s.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
