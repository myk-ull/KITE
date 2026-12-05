"""C6. Make a 2 m line at 0.36 m/s and 1.3 m, then fly it if you pass --fly."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser
from config import load_config
from player import main as play
from trajectory import write_straight

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = link_parser("Build the 2 m line and fly it with method A or method B.")
    parser.add_argument("--method", choices=("A", "B"), default="A")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    setup = load_config(args.config)
    output = ROOT / "trajectories" / "c6_straight.json"
    try:
        path, direction = write_straight(setup, output)
    except RuntimeError as ex:
        print(ex)
        return 1
    print(f"Wrote {path} along {direction}.")
    forwarded = ["--trajectory", str(path), "--method", args.method, "--check", "C6"]
    if args.config:
        forwarded.extend(["--config", str(args.config)])
    if args.ssid:
        forwarded.extend(["--ssid", args.ssid])
    if args.fly:
        forwarded.append("--fly")
    if args.dry_run:
        forwarded.append("--dry-run")
    if args.plot:
        forwarded.append("--plot")
    code = play(forwarded)
    if args.fly:
        print("Measure the position error at the middle and at the end. Record which method is smoother.")
        print("Write the errors in README, section C6.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
