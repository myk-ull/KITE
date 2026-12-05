"""C7. Fly a trajectory file from the simulator with method A and method B."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap

bootstrap.install()

from checks.common import link_parser
from player import main as play


def main(argv: list[str] | None = None) -> int:
    parser = link_parser("Fly a simulator trajectory. Run it again with the other method.")
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--method", choices=("A", "B"), default="A")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    forwarded = ["--trajectory", str(args.trajectory), "--method", args.method, "--check", "C7"]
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
        print("Measure the errors as in C6. Select the better method and write the reason in README, section C7.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
