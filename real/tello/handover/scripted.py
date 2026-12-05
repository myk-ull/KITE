"""Single-Tello SDK playback for a surveyed, separated-height rehearsal."""

from __future__ import annotations

import argparse
import json
import math
import os
import select
import socket
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from .flight_log import FlightLog
from .playback import room_samples, sample_at

PERIOD = 1 / 20  # Handoff section 10.9, velocity-stream method.
HOST = "192.168.10.1"


class Link:
    """One command socket and one state listener, on the Tello Wi-Fi network."""

    def __init__(self, resources, log):
        self.log = log
        self.cmd = resources.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        self.cmd.connect((HOST, 8889))
        self.state = resources.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        self.state.bind(("", 8890))
        self.fields = {}
        self.arrived = -math.inf
        self.seq = 0
        self.pending = None

    def send(self, command, expect_reply=False):
        self.seq += 1
        if expect_reply:
            self.pending = self.seq
        self.cmd.send(command.encode("ascii"))
        self.log.write(
            "command", time.monotonic(), {"command_id": self.seq, "command": command, "expects_reply": expect_reply}
        )
        return self.seq

    def poll(self, timeout):
        ready, _, _ = select.select([self.state, self.cmd], [], [], max(0, timeout))
        if self.state in ready:
            packet, peer = self.state.recvfrom(65535)
            if peer[0] == HOST:
                now = time.monotonic()
                raw = packet.decode("ascii", errors="replace").strip()
                fields = dict(item.split(":", 1) for item in raw.split(";") if ":" in item)
                if fields:
                    self.fields, self.arrived = fields, now
                self.log.write("state", now, {"fields": fields, "raw": raw})
        if self.cmd in ready:
            reply = self.cmd.recv(2048).decode("ascii", errors="replace").strip()
            self.log.write("reply", time.monotonic(), {"command_id": self.pending, "reply": reply})
            self.pending = None
            return reply
        return None


def positive(settings, key):
    v = settings[key]
    if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"set {key} to a measured positive number")
    return v


def prepare(rows, cfg, limits, method):
    for name in (
        "max_state_age_s",
        "command_timeout_s",
        "height_tolerance_m",
        "climb_speed_m_s",
        "position_tolerance_m",
        "max_climb_time_s",
        "landed_height_m",
    ):
        positive(cfg, name)
    battery = positive(cfg, "min_battery_pct")
    if cfg["landed_height_m"] >= 1.3:
        raise ValueError("floor confirmation height must be below the flight band")
    if battery >= 100:
        raise ValueError("min_battery_pct must be below 100")
    for key in ("stick_per_m_s", "go_axis_signs", "yaw_rad_per_degree"):
        values = cfg[key] if key != "yaw_rad_per_degree" else [cfg[key]]
        if len(values) != (1 if key == "yaw_rad_per_degree" else 3) or any(
            type(v) not in (float, int) or not math.isfinite(v) or v == 0 for v in values
        ):
            raise ValueError(f"invalid calibration for {key}")
    if any(abs(s) != 1 for s in cfg["go_axis_signs"]):
        raise ValueError("go_axis_signs must contain three signed unit values")
    path = [dict(r) for r in rows]
    first = path[0]
    if method == "velocity" and any(first[k] for k in ("vx", "vy", "vz")):
        lead = positive(cfg, "lead_in_s")
        entry = {"t": first["t"] - lead}
        for axis in "xyz":
            entry[axis] = first[axis] - first["v" + axis] * lead / 2
            entry["v" + axis] = 0.0
        path.insert(0, entry)
    bounds = (limits["x_bounds"], limits["y_bounds"], (1.3, limits["ceiling"] - limits["clearance"]))

    def in_bounds(axis, value):
        lo, hi = bounds["xyz".index(axis)]
        if value < lo or value > hi or (axis == "z" and value == hi):
            raise ValueError(f"commanded path leaves the {axis} bounds")

    for axis in "xyz":
        in_bounds(axis, path[0][axis])
    if method == "segments":
        for a, b in zip(path, path[1:]):
            go_command(a, b, 0, cfg["go_axis_signs"])
            speed = math.dist([a[k] for k in "xyz"], [b[k] for k in "xyz"]) / (b["t"] - a["t"])
            if not limits["speed_bounds"][0] <= speed <= limits["speed_bounds"][1]:
                raise ValueError("segment displacement and timing exceed configured speed bounds")
    if method == "velocity":
        pos = {k: path[0][k] for k in "xyz"}
        for a, b in zip(path, path[1:]):
            dt = b["t"] - a["t"]
            for axis in "xyz":
                v, w = a["v" + axis], b["v" + axis]
                if v * w < 0:  # Interior extremum of the integrated linear velocity.
                    in_bounds(axis, pos[axis] + 0.5 * v * dt * v / (v - w))
                pos[axis] += 0.5 * (v + w) * dt
                in_bounds(axis, pos[axis])
                if abs(pos[axis] - b[axis]) > cfg["position_tolerance_m"]:
                    raise ValueError("integrated velocities disagree with exported positions")
        for row in path:
            horizontal = math.hypot(row["vx"], row["vy"])
            if any(abs(k * v) > 100 for k, v in zip(cfg["stick_per_m_s"], (horizontal, horizontal, row["vz"]))):
                raise ValueError("velocity exceeds calibrated SDK stick range")
    if not 1 <= abs(round(cfg["stick_per_m_s"][2] * cfg["climb_speed_m_s"])) <= 100:
        raise ValueError("climb speed exceeds calibrated vertical stick range")
    return path


def go_command(a, b, yaw, signs):
    dx, dy, dz = (b[k] - a[k] for k in "xyz")
    c, s = math.cos(yaw), math.sin(yaw)
    xyz = [round(v * k * 100) for v, k in zip((c * dx + s * dy, -s * dx + c * dy, dz), signs)]
    requested = 100 * math.hypot(dx, dy, dz) / (b["t"] - a["t"])
    speed = round(requested)
    if max(map(abs, xyz)) > 500 or max(map(abs, xyz)) <= 20 or not 10 <= requested <= 100:
        raise ValueError("segment cannot be encoded within handoff section 10.10 SDK limits")
    return f"go {xyz[0]} {xyz[1]} {xyz[2]} {speed}"


class OperatorStop(Exception):
    pass


def console_controls(controls):
    """Read complete operator commands without blocking telemetry processing."""
    pending = b""
    while data := os.read(0, 1024):
        pending += data
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            action = line.strip().lower().decode("ascii", errors="ignore")
            if action in controls:
                controls[action].set()
    controls["land"].set()


def run(link, path, cfg, limits, method, clock=time.monotonic, controls=None):
    controls = controls or {}

    def requested(action):
        return action in controls and controls[action].is_set()

    ceiling = limits["ceiling"] - limits["clearance"]

    def health(on_path=False):
        if requested("emergency") or requested("land") or requested("hold"):
            raise OperatorStop
        return telemetry(on_path)

    def telemetry(on_path=False):
        if clock() - link.arrived > cfg["max_state_age_s"]:
            raise RuntimeError("stale Tello state")
        battery, height, yaw = (float(link.fields[k]) for k in ("bat", "tof", "yaw"))
        height /= 100  # SDK ToF centimetres, flat floor at room z=0.
        if not (
            cfg["min_battery_pct"] < battery <= 100
            and math.isfinite(yaw)
            and 0 <= height < ceiling
            and (not on_path or height >= 1.3)
        ):
            raise RuntimeError("battery, heading or height outside flight limits")
        return height, yaw

    def request(command, guard=None):
        link.send(command, True)
        deadline = clock() + cfg["command_timeout_s"]
        while clock() < deadline:
            reply = link.poll(min(PERIOD, deadline - clock()))
            if guard:
                guard()
            if reply is not None:
                if not command.endswith("?") and reply.lower() != "ok":
                    raise RuntimeError(f"{command}: {reply}")
                return reply
        raise TimeoutError(command)

    request("command")
    version = request("sdk?")
    if not version or not version.replace(".", "").isdigit():
        raise RuntimeError(f"invalid SDK version reply: {version}")
    if not cfg["min_battery_pct"] < int(request("battery?")) <= 100:
        raise RuntimeError("battery below preflight requirement")
    deadline = clock() + cfg["max_state_age_s"]
    while not link.fields and clock() < deadline:
        link.poll(PERIOD)
    ground_height, zero_yaw = telemetry()
    if ground_height > cfg["landed_height_m"]:
        raise RuntimeError("preflight height is above the measured floor threshold")
    if any(event.is_set() for event in controls.values()):
        return
    first = path[0]

    def tick(deadline, on_path):
        while clock() < deadline:
            link.poll(min(PERIOD, deadline - clock()))
            health(on_path)

    try:
        request("takeoff", health)
        deadline = clock() + cfg["max_climb_time_s"]
        while True:
            height, _ = health()
            error = first["z"] - height
            if abs(error) <= cfg["height_tolerance_m"] and height >= 1.3:
                break
            if clock() >= deadline:
                raise TimeoutError("could not establish start height")
            vz = math.copysign(cfg["climb_speed_m_s"], error)
            link.send(f"rc 0 0 {round(vz * cfg['stick_per_m_s'][2])} 0")
            tick(clock() + PERIOD, False)
        link.send("rc 0 0 0 0")
        start = clock()
        link.log.write("plan", start, {"trajectory": path, "method": method})
        if method == "segments":
            for a, b in zip(path, path[1:]):
                _, yaw = health(True)
                request(
                    go_command(a, b, (yaw - zero_yaw) * cfg["yaw_rad_per_degree"], cfg["go_axis_signs"]),
                    lambda: health(True),
                )
        else:
            while True:
                now = clock()
                stamp = first["t"] + now - start
                if stamp >= path[-1]["t"]:
                    break
                _, yaw = health(True)
                yaw = (yaw - zero_yaw) * cfg["yaw_rad_per_degree"]
                row = sample_at(path, stamp)
                c, s = math.cos(yaw), math.sin(yaw)
                body = (s * row["vx"] - c * row["vy"], c * row["vx"] + s * row["vy"], row["vz"])
                sticks = [round(v * k) for v, k in zip(body, cfg["stick_per_m_s"])]
                link.send(f"rc {sticks[0]} {sticks[1]} {sticks[2]} 0")
                tick(min(now + PERIOD, start + path[-1]["t"] - first["t"]), True)
    except OperatorStop:
        if requested("hold") and not requested("emergency") and not requested("land"):
            # Stop the script. Holding cannot resume from an unmeasured position.
            link.send("stop", True)
            while not requested("emergency") and not requested("land"):
                telemetry()
                link.send("rc 0 0 0 0")
                until = clock() + PERIOD
                while clock() < until:
                    link.poll(until - clock())
    finally:
        # Always attempt landing, including when takeoff acknowledgement is lost.
        try:
            link.send("rc 0 0 0 0")
        finally:
            if requested("emergency"):
                link.send("emergency")
            else:
                link.send("land", True)
                deadline = clock() + cfg["command_timeout_s"]
                # A delayed acknowledgement may belong to an interrupted command.
                # Confirm the observed floor height from a new state packet.
                sent = clock()
                while clock() < deadline:
                    link.poll(min(PERIOD, deadline - clock()))
                    if requested("emergency"):
                        link.send("emergency")
                        break
                    if (
                        link.arrived > sent
                        and 0 <= float(link.fields.get("tof", "nan")) / 100 <= cfg["landed_height_m"]
                    ):
                        break
                else:
                    link.send("land", True)
                    raise RuntimeError("landing unconfirmed; repeated land command; check the aircraft")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("--method", choices=("velocity", "segments"), required=True)
    parser.add_argument("--fly", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    try:
        export = json.loads(args.export.read_text())
        settings = json.loads(args.settings.read_text())
        limits, cfg = settings["limits"], settings["flight"]
        path = prepare(list(room_samples(export, **limits)), cfg, limits, args.method)
        first = path[0]
        print(f"Takeoff mark in room metres: x={first['x']:.3f}, y={first['y']:.3f}. Face room +x.")
        if args.fly:
            if args.log is None:
                parser.error("--fly requires --log")
            if input("Confirm Tello alone, guards fitted, clear room and surveyed mark. Type FLY: ") != "FLY":
                return
            with ExitStack() as resources:
                log = resources.enter_context(FlightLog(args.log))
                print("Commands: hold, land or emergency, then Return. Ctrl-C requests landing.")
                controls = {name: threading.Event() for name in ("hold", "land", "emergency")}
                threading.Thread(target=console_controls, args=(controls,), daemon=True).start()
                run(Link(resources, log), path, cfg, limits, args.method, controls=controls)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
