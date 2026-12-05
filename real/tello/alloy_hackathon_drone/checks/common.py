"""Shared pieces for the flight checks."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import RoomSetup, load_config


def link_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--ssid", default="", help="Tello Wi-Fi name. Leave empty if this laptop is already joined.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--fly", action="store_true", help="Arm the motors. Without this flag the check only prints the steps.")
    return parser


def load(path: Path | None) -> RoomSetup:
    return load_config(path)
