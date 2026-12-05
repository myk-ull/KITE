"""Per-flight JSON Lines capture for ground checks and offline rehearsal.

Use one file per flight, for example `20261205-1430_C6_methodA.jsonl`.
Each line contains `kind`, `t`, and `payload`. Plan and track records also
carry the shared stream label `frame: "room"`. Record `t` is in laptop
monotonic seconds. Use the same clock for every event in the recording.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from contracts.log_schema import TRAJECTORY_COLUMNS


class FlightLog:
    """Create a new UTF-8 log at path and close it on context exit.

    The parent directory must exist. Each completed line is flushed to the
    OS. Use a single writer and record events in the order calls arrive.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._output = None

    def __enter__(self):
        if self._output is not None:
            raise RuntimeError("FlightLog context is already open")
        self._output = self.path.open("x", encoding="utf-8", newline="\n", buffering=1)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        output = self._output
        self._output = None
        output.close()

    def write(self, kind: str, t: float, payload: dict) -> None:
        """Write a JSON object payload with the event's monotonic timestamp.

        `plan` records the converted path in `trajectory`, an array of
        objects with the shared trajectory columns. Each sample's `t` is
        path time in seconds. Positions are metres and velocities are m/s.
        `state` records packet `raw` text and all packet `fields` at arrival.
        `command` records `command` text at send time. `reply` records `reply`
        text at receipt time. Use the same `command_id` in both payloads to
        correlate them. `track` records the complete TelloTrack message at
        its state-packet timestamp, including `pos`, `vel`, and `source`.
        """
        if self._output is None:
            raise RuntimeError("FlightLog.write requires an open context")
        if kind not in ("plan", "state", "command", "reply", "track"):
            raise ValueError(f"unknown flight record kind: {kind!r}")
        if type(t) not in (float, int) or not math.isfinite(t):
            raise ValueError("record timestamp must be a finite number of seconds")
        if not isinstance(payload, dict):
            raise TypeError("record payload must be a JSON object")

        record = {"kind": kind, "t": t, "payload": payload}
        if kind in ("plan", "track"):
            record["frame"] = "room"
        if kind == "plan":
            samples = payload.get("trajectory")
            if not isinstance(samples, (list, tuple)) or any(
                not isinstance(sample, dict) or any(column not in sample for column in TRAJECTORY_COLUMNS)
                for sample in samples
            ):
                columns = ", ".join(TRAJECTORY_COLUMNS)
                raise ValueError(f"plan trajectory must contain objects with columns {columns}")

        line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self._output.write(line + "\n")
