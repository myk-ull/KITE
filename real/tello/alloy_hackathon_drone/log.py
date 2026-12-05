"""One JSONL file per flight. Each record has the laptop monotonic time."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from api import TelloTrack

LOG_DIR = Path(__file__).resolve().parent / "logs"


class FlightLog:
    def __init__(self, check: str, method: str = "") -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M")
        suffix = f"_{method}" if method else ""
        self.path = LOG_DIR / f"{stamp}_{check}{suffix}"
        self._handle = self.path.open("a", encoding="utf-8")
        self.state_times: list[float] = []
        self.state_examples: list[dict] = []

    def close(self) -> None:
        self._handle.close()

    def header(self, **fields: object) -> None:
        self.write({"type": "header", **fields})

    def event(self, name: str, **fields: object) -> None:
        self.write({"type": "event", "event": name, **fields})

    def plan(self, samples: list[dict]) -> None:
        self.write({"type": "plan", "frame": "room", "samples": samples})

    def state(self, arrived: float, raw: str, fields: dict) -> None:
        self.state_times.append(arrived)
        if len(self.state_examples) < 3:
            self.state_examples.append(dict(fields))
        self.write({"type": "state", "t": arrived, "raw": raw, "fields": fields})

    def track(self, message: TelloTrack, reasons: list[str]) -> None:
        body = asdict(message)
        body["reasons"] = reasons
        self.write({"type": "track", **body})

    def observe(self, sent: float, command: str, reply: str | None, replied: float | None) -> None:
        self.write(
            {
                "type": "command",
                "t": sent,
                "command": command,
                "reply": reply,
                "t_reply": replied,
            }
        )

    def write(self, body: dict) -> None:
        body.setdefault("t", time.monotonic())
        body.setdefault("wall", time.strftime("%Y-%m-%dT%H:%M:%S"))
        self._handle.write(json.dumps(body, ensure_ascii=False) + "\n")
        self._handle.flush()
