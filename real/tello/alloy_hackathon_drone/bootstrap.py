"""Put this folder, library_drone, and the airleague repo on sys.path."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
LIBRARY = REPO / "real" / "tello" / "library_drone"


def install() -> None:
    for path in (ROOT, LIBRARY, REPO):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
