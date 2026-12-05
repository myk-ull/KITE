"""Fly a converted trajectory open-loop and publish TelloTrack.

Nothing takes off unless you pass --fly.
h holds, l lands, e cuts the motors. e is the only emergency key.
"""

from __future__ import annotations

import argparse
import builtins
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import bootstrap

bootstrap.install()

from djitellopy import Tello
from tello_lib import TelloFlyer, WifiError, join_tello
from tello_lib.flyer import STICK_PERIOD_S

from config import RoomSetup, flight_blockers, load_config, path_blockers
from contracts.log_schema import TRAJECTORY_COLUMNS
from log import FlightLog
from segments import build_segments, legal_go
from track import PlanState, Publisher
from trajectory import LoadedPath, Sample, cm_s, load_trajectory, round_half_up, sample_at

# SDK up/down distance, Tello SDK.
_UP_MIN_CM = 20
_UP_MAX_CM = 500
# Same floor reading TelloFlyer.wait_until_landed already uses.
_FLOOR_CM = 20
# Setup 6.7 measures the marks to 1 cm.
_MARK_GRAIN_M = 0.01


@dataclass
class Control:
    hold: threading.Event = field(default_factory=threading.Event)
    land: threading.Event = field(default_factory=threading.Event)
    emergency: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    host: str = "192.168.10.1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fly a Tello path from a game-frame trajectory file.")
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--method", choices=("A", "B"), default="A")
    parser.add_argument("--check", default="flight")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--ssid", default="")
    parser.add_argument("--fly", action="store_true", help="Arm the motors. Without this flag the program only checks the file.")
    parser.add_argument("--dry-run", action="store_true", help="Print the checks and the method A commands. Do not connect.")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--then-silence", action="store_true", help="After the path, hover and stop every command (check C8).")
    parser.add_argument("--silence-only", action="store_true", help="Take off, climb, and stop every command (check C8).")
    args = parser.parse_args(argv)
    if args.plot and args.fly and not args.dry_run:
        return _with_plot(args)
    return run(args)


def run(args: argparse.Namespace) -> int:
    setup = load_config(args.config)
    print(f"Config {setup.path}")
    for note in path_blockers(setup):
        print(f"OPEN: {note}")
    if args.silence_only:
        return _silence_only(args, setup)
    if args.trajectory is None:
        print("Pass --trajectory with a game-frame file from sim/scenario.py.")
        return 1
    loaded = load_trajectory(args.trajectory, setup, args.method)
    _print_file(loaded)
    if loaded.file_failures:
        print("Send this file and these checks to the simulator owner. The file was not changed.")
        return 1
    blockers = flight_blockers(setup)
    if args.dry_run:
        _print_commands(loaded, setup, args.method)
        if blockers:
            print("Dry run only. A flight is blocked until the OPEN items above are filled in.")
        return 0
    if not args.fly:
        print("Checks finished. Pass --fly when the room is clear and the propeller guards are on.")
        return 0
    if blockers:
        print("Flight blocked.")
        for line in blockers:
            print(f"  {line}")
        return 1
    return _fly(args, setup, loaded)


def _with_plot(args: argparse.Namespace) -> int:
    from plot import open_plot

    box: dict[str, int] = {}
    control_holder: dict[str, Control] = {}
    args.plot = False

    def flight() -> None:
        try:
            box["code"] = run(args)
        except Exception as ex:
            print(f"Flight failed: {ex}")
            box["code"] = 1
        finally:
            root.after(0, root.quit)

    def emergency() -> None:
        control = control_holder.get("control")
        if control is not None:
            _cut_motors(control)

    root = open_plot(
        on_hold=lambda: _press(control_holder, "hold"),
        on_land=lambda: _press(control_holder, "land"),
        on_emergency=emergency,
    )
    worker = threading.Thread(target=flight, name="tello-flight", daemon=False)
    _PLOT_CONTROL["holder"] = control_holder
    worker.start()
    root.protocol("WM_DELETE_WINDOW", lambda: (_press(control_holder, "land"), root.quit()))
    root.mainloop()
    worker.join()
    return int(box.get("code", 1))


_PLOT_CONTROL: dict = {}


def _fly(args: argparse.Namespace, setup: RoomSetup, loaded: LoadedPath) -> int:
    label = f"method{args.method.upper()}"
    log = FlightLog(args.check, label)
    control = Control()
    holder = _PLOT_CONTROL.get("holder")
    if isinstance(holder, dict):
        holder["control"] = control
    flyer: TelloFlyer | None = None
    publisher: Publisher | None = None
    keys: threading.Thread | None = None
    try:
        log.header(check=args.check, method=label, config=setup.public(), trajectory=str(loaded.source))
        log.plan([_room_row(sample) for sample in loaded.samples])
        flyer = _connect(args.ssid, log)
        control.host = flyer.host
        plan = PlanState(samples=loaded.samples)
        publisher = Publisher(flyer, setup, log, plan)
        publisher.start()
        keys = threading.Thread(target=_keys, args=(control, flyer.host), name="tello-keys", daemon=True)
        keys.start()
        _preflight(flyer, setup, control)
        _capture_yaw(flyer, plan)
        print("Keys: h hold, l land, e emergency. e is the only key that cuts the motors.")
        _takeoff(flyer, plan)
        _climb(flyer, setup, plan, loaded.samples, log, control)
        stop = _lead_in(flyer, setup, plan, loaded.samples, control, publisher)
        if stop is None:
            stop = _play(flyer, setup, plan, loaded.samples, args.method, control, publisher)
        if control.emergency.is_set():
            flyer.emergency()
            log.event("emergency")
            return 1
        if args.then_silence and stop is None and not control.land.is_set():
            _silence(flyer, plan, log, control)
        if flyer.state().flying and not control.emergency.is_set():
            _land(flyer, log, stop or "end")
        return 0 if stop is None else 1
    except Exception as ex:
        print(f"Flight failed: {ex}")
        if log is not None:
            log.event("failed", error=str(ex))
        if flyer is not None and flyer.state().flying and not control.emergency.is_set():
            try:
                _land(flyer, log, "fault")
            except Exception as land_error:
                print(f"Land failed: {land_error}")
        return 1
    finally:
        control.done.set()
        if publisher is not None:
            publisher.stop()
        if flyer is not None:
            try:
                flyer.shutdown()
            except Exception:
                pass
        log.close()
        print(f"Log {log.path}")


def _silence_only(args: argparse.Namespace, setup: RoomSetup) -> int:
    if not args.fly:
        print("Pass --fly to take off, climb, and then stop every command.")
        return 0
    log = FlightLog(args.check or "C8", "silence")
    control = Control()
    flyer: TelloFlyer | None = None
    publisher: Publisher | None = None
    try:
        log.header(check=args.check, method="silence", config=setup.public())
        flyer = _connect(args.ssid, log)
        control.host = flyer.host
        plan = PlanState()
        publisher = Publisher(flyer, setup, log, plan)
        publisher.start()
        threading.Thread(target=_keys, args=(control, flyer.host), name="tello-keys", daemon=True).start()
        if setup.low_battery_pct is not None:
            _preflight(flyer, setup, control)
        else:
            _arm()
        _capture_yaw(flyer, plan)
        _takeoff(flyer, plan)
        _up_to(flyer, 130, log)
        _silence(flyer, plan, log, control)
        if flyer.state().flying and not control.emergency.is_set():
            _land(flyer, log, "silence-end")
        return 0
    except Exception as ex:
        print(f"Flight failed: {ex}")
        log.event("failed", error=str(ex))
        return 1
    finally:
        control.done.set()
        if publisher is not None:
            publisher.stop()
        if flyer is not None:
            try:
                flyer.shutdown()
            except Exception:
                pass
        log.close()
        print(f"Log {log.path}")


def _connect(ssid: str, log: FlightLog) -> TelloFlyer:
    if ssid:
        print(f"Joining {ssid}.")
        join_tello(ssid)
    flyer = TelloFlyer(stream_on_connect=False)
    flyer.command_observer = log.observe
    flyer.connect()
    sdk = flyer.send_once("sdk?")
    battery = flyer.send_once("battery?")
    print(f"SDK {sdk}  battery? {battery}")
    log.event("connected", sdk=sdk, battery_query=battery)
    return flyer


def _preflight(flyer: TelloFlyer, setup: RoomSetup, control: Control) -> None:
    deadline = time.monotonic() + float(setup.stale_link_s or 0)
    packet = None
    while time.monotonic() <= deadline:
        if control.emergency.is_set():
            raise RuntimeError("emergency")
        arrived, _raw, fields = flyer.latest_state()
        if arrived is not None and fields:
            packet = (arrived, fields)
            break
        time.sleep(STICK_PERIOD_S)
    if packet is None:
        raise RuntimeError("the state stream did not arrive.")
    arrived, fields = packet
    age = time.monotonic() - arrived
    if setup.stale_link_s is not None and age > setup.stale_link_s:
        raise RuntimeError(f"the state stream is {age:.2f} s old.")
    battery = fields.get("bat")
    if setup.low_battery_pct is not None and battery is not None and float(battery) < setup.low_battery_pct:
        raise RuntimeError(f"battery {battery}% is below {setup.low_battery_pct}%.")
    mark = setup.takeoff_mark_m
    print(f"Takeoff mark {mark} m. The arrow must point along room +x.")
    _arm()


def _arm() -> None:
    print("WARNING: propellers can cause injury. Keep people out of the flight area.")
    print("Propeller guards must be on. Do not stand under the Tello.")
    input("Press Enter to arm the flight. ")


def _takeoff(flyer: TelloFlyer, plan: PlanState) -> None:
    flyer.takeoff()
    _capture_yaw(flyer, plan)


def _capture_yaw(flyer: TelloFlyer, plan: PlanState) -> None:
    _arrived, _raw, fields = flyer.latest_state()
    yaw = fields.get("yaw")
    if yaw is not None and plan.snapshot()["yaw_ref_deg"] is None:
        plan.set(yaw_ref_deg=float(yaw))


def _climb(flyer: TelloFlyer, setup: RoomSetup, plan: PlanState, samples: list[Sample], log: FlightLog, control: Control) -> None:
    _raise_if_stopped(control)
    plan.set(phase="climb")
    _arrived, _raw, fields = flyer.latest_state()
    height_cm = fields.get("h")
    if height_cm is None:
        raise RuntimeError("the state stream has no height.")
    start = samples[0].pos
    mark = setup.takeoff_mark_m
    if mark is None or setup.axis is None:
        raise RuntimeError("the takeoff mark or the axis map is OPEN.")
    horizontal = math.dist((mark[0], mark[1]), (start[0], start[1]))
    if horizontal > _MARK_GRAIN_M:
        delta = (start[0] - mark[0], start[1] - mark[1], start[2] - float(height_cm) / 100.0)
        command_cm = setup.axis.go_cm(delta, _room_yaw(flyer, plan, setup))
        speed = cm_s(samples[0].speed_m_s)
        if not legal_go(*command_cm):
            raise RuntimeError(f"climb go {command_cm[0]} {command_cm[1]} {command_cm[2]} is outside the SDK go limits.")
        command = f"go {command_cm[0]} {command_cm[1]} {command_cm[2]} {speed}"
        _require_ok(flyer, command)
        return
    _up_to(flyer, round_half_up(start[2] * 100.0), log)


def _up_to(flyer: TelloFlyer, target_cm: int, log: FlightLog) -> None:
    _arrived, _raw, fields = flyer.latest_state()
    height_cm = fields.get("h")
    if height_cm is None:
        raise RuntimeError("the state stream has no height.")
    diff = target_cm - int(float(height_cm))
    if abs(diff) < _UP_MIN_CM:
        log.event("climb", note="height is inside the SDK 20 cm minimum step of the target.")
        print(f"Height {height_cm} cm. The SDK up/down minimum is {_UP_MIN_CM} cm, so no climb command was sent.")
        return
    if abs(diff) > _UP_MAX_CM:
        raise RuntimeError(f"climb of {abs(diff)} cm is outside the SDK up/down range {_UP_MIN_CM}–{_UP_MAX_CM} cm.")
    command = f"{'up' if diff > 0 else 'down'} {abs(diff)}"
    _require_ok(flyer, command)


def _lead_in(flyer, setup, plan, samples, control, publisher: Publisher) -> str | None:
    plan.set(phase="lead", lead_fraction=0.0)
    started = time.monotonic()
    duration = float(setup.lead_in_s or 0)
    while time.monotonic() - started < duration:
        stop = _stop_reason(control, publisher)
        if stop:
            return stop
        fraction = (time.monotonic() - started) / duration if duration else 1.0
        plan.set(lead_fraction=fraction)
        velocity = tuple(fraction * part for part in samples[0].vel)
        _set_velocity(flyer, setup, plan, velocity)
        time.sleep(STICK_PERIOD_S)
    plan.set(lead_fraction=1.0)
    return None


def _play(flyer, setup, plan, samples, method: str, control, publisher: Publisher) -> str | None:
    started = time.monotonic()
    plan.set(phase="play", play_t0=started, frozen_elapsed_s=None)
    if method.upper() == "A":
        return _play_segments(flyer, setup, plan, samples, started, control, publisher)
    return _play_velocity(flyer, setup, plan, samples, started, control, publisher)


def _play_segments(flyer, setup, plan, samples, started, control, publisher: Publisher) -> str | None:
    if setup.axis is None:
        raise RuntimeError("axis map is OPEN.")
    for segment in build_segments(samples, setup.axis):
        stop = _stop_reason(control, publisher)
        if stop == "hold":
            plan.set(phase="hold", frozen_elapsed_s=time.monotonic() - started)
            flyer.hover()
            return _wait_release(control, publisher)
        if stop:
            return stop
        command = segment.command(samples, setup.axis, _room_yaw(flyer, plan, setup))
        _require_ok(flyer, command)
    return None


def _play_velocity(flyer, setup, plan, samples, started, control, publisher: Publisher) -> str | None:
    duration = samples[-1].t - samples[0].t
    while time.monotonic() - started < duration:
        stop = _stop_reason(control, publisher)
        if stop == "hold":
            plan.set(phase="hold", frozen_elapsed_s=time.monotonic() - started)
            flyer.hover()
            return _wait_release(control, publisher)
        if stop:
            return stop
        elapsed = time.monotonic() - started
        sample = sample_at(samples, samples[0].t + elapsed - setup.applied_lag_s)
        _set_velocity(flyer, setup, plan, sample.vel)
        time.sleep(STICK_PERIOD_S)
    flyer.hover()
    return None


def _silence(flyer: TelloFlyer, plan: PlanState, log: FlightLog, control: Control) -> None:
    plan.set(phase="silence")
    flyer.hover()
    time.sleep(STICK_PERIOD_S)
    flyer.pause_commands(True)
    log.event("command_loss", note="stick commands and the idle query are stopped")
    print("Commands stopped. Watch the Tello. Press Enter to end the observation, or l to land.")
    finished = threading.Event()

    def wait_enter() -> None:
        try:
            input()
        except EOFError:
            pass
        finished.set()

    threading.Thread(target=wait_enter, name="tello-silence", daemon=True).start()
    while not finished.is_set():
        if control.emergency.is_set() or control.land.is_set():
            break
        _arrived, _raw, fields = flyer.latest_state()
        height = fields.get("h")
        if height is not None and float(height) <= _FLOOR_CM:
            log.event("command_loss_low", height_cm=height)
            print(f"Height is {height} cm.")
            break
        time.sleep(STICK_PERIOD_S)
    flyer.pause_commands(False)


def _set_velocity(flyer: TelloFlyer, setup: RoomSetup, plan: PlanState, velocity: tuple[float, float, float]) -> None:
    if setup.axis is None or not setup.rc_m_per_s_per_stick:
        raise RuntimeError("rc scale or axis map is OPEN.")
    sticks = setup.axis.sticks(velocity, _room_yaw(flyer, plan, setup), setup.rc_m_per_s_per_stick)
    channels = tuple(round_half_up(stick) for stick in sticks)
    if any(abs(channel) > 100 for channel in channels):
        raise RuntimeError(f"rc {channels} is outside the SDK range -100..100.")
    flyer.set_rc(channels[0], channels[1], channels[2], 0)


def _room_yaw(flyer: TelloFlyer, plan: PlanState, setup: RoomSetup) -> float:
    if setup.axis is None:
        return 0.0
    ref = plan.snapshot()["yaw_ref_deg"]
    _arrived, _raw, fields = flyer.latest_state()
    yaw = fields.get("yaw")
    if ref is None or yaw is None:
        return 0.0
    return setup.axis.room_yaw(float(yaw), float(ref))


def _require_ok(flyer: TelloFlyer, command: str) -> None:
    reply = flyer.send_once(command, timeout=_timeout(command))
    if "ok" not in reply.lower():
        raise RuntimeError(f"{command} replied {reply}")


def _timeout(command: str) -> int:
    parts = command.split()
    duration = 0.0
    if parts[0] == "go" and len(parts) == 5:
        x, y, z, speed = (int(part) for part in parts[1:])
        if speed:
            duration = math.sqrt(x * x + y * y + z * z) / speed
    elif parts[0] == "curve" and len(parts) == 8:
        numbers = [int(part) for part in parts[1:]]
        speed = numbers[-1]
        if speed:
            mid = math.sqrt(numbers[0] ** 2 + numbers[1] ** 2 + numbers[2] ** 2)
            end = math.sqrt(numbers[3] ** 2 + numbers[4] ** 2 + numbers[5] ** 2)
            duration = (mid + end) / speed
    return int(math.ceil(duration)) + int(Tello.RESPONSE_TIMEOUT)


def _land(flyer: TelloFlyer, log: FlightLog, reason: str) -> None:
    log.event("land", reason=reason)
    flyer.pause_commands(False)
    flyer.hover()
    flyer.land()
    flyer.wait_until_landed()


def _stop_reason(control: Control, publisher: Publisher) -> str | None:
    if control.emergency.is_set():
        return "emergency"
    if control.land.is_set() or publisher.land.is_set():
        return "land"
    if control.hold.is_set():
        return "hold"
    return None


def _raise_if_stopped(control: Control) -> None:
    if control.emergency.is_set():
        raise RuntimeError("emergency")
    if control.land.is_set():
        raise RuntimeError("land requested")


def _wait_release(control: Control, publisher: Publisher) -> str:
    while True:
        reason = _stop_reason(control, publisher)
        if reason and reason != "hold":
            return reason
        time.sleep(STICK_PERIOD_S)


def _keys(control: Control, host: str) -> None:
    if sys.platform != "win32":
        _keys_posix(control, host)
        return
    import msvcrt

    while not control.done.is_set():
        if msvcrt.kbhit():
            key = msvcrt.getwch().lower()
            if key == "e":
                print("Emergency.")
                _send_emergency(host)
                control.emergency.set()
            elif key == "l":
                print("Land.")
                control.land.set()
            elif key == "h":
                print("Hold.")
                control.hold.set()
        time.sleep(STICK_PERIOD_S)


# macOS / Linux keys. One reader owns the terminal (cbreak, no Enter needed). While a question from input() is open
# the letters go to the answer, so e / l / h would be typed, not acted on: Esc is the emergency key at all times.
_ORIG_INPUT = builtins.input
_READER = {"active": False, "asking": threading.Event(), "lines": queue.Queue(), "in_orig": threading.Event()}


def _input(prompt: object = "") -> str:
    if not _READER["active"]:
        _READER["in_orig"].set()
        try:
            return _ORIG_INPUT(prompt)
        finally:
            _READER["in_orig"].clear()
    sys.stdout.write(str(prompt))
    sys.stdout.flush()
    _READER["asking"].set()
    try:
        return _READER["lines"].get()
    finally:
        _READER["asking"].clear()


if sys.platform != "win32":
    builtins.input = _input


def _keys_posix(control: Control, host: str) -> None:
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    if not os.isatty(fd):
        print("No terminal: the e / l / h keys are off. Use Ctrl-C.")
        return
    while _READER["in_orig"].is_set() and not control.done.is_set():   # an Enter prompt started first: let it finish
        time.sleep(STICK_PERIOD_S)
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    _READER["active"] = True
    print("Keys: e emergency (Esc also, even while a question is open), l land, h hold.")
    buf: list[str] = []
    try:
        while not control.done.is_set():
            if not select.select([fd], [], [], STICK_PERIOD_S)[0]:
                continue
            ch = os.read(fd, 1).decode(errors="ignore")
            if ch == "\x1b" or (ch.lower() == "e" and not _READER["asking"].is_set()):
                print("\nEmergency.")
                _send_emergency(host)
                control.emergency.set()
            elif _READER["asking"].is_set():
                if ch in ("\r", "\n"):
                    sys.stdout.write("\n")
                    _READER["lines"].put("".join(buf))
                    buf.clear()
                elif ch in ("\x7f", "\b"):
                    if buf:
                        buf.pop()
                        sys.stdout.write("\b \b")
                else:
                    buf.append(ch)
                    sys.stdout.write(ch)
                sys.stdout.flush()
            elif ch.lower() == "l":
                print("Land.")
                control.land.set()
            elif ch.lower() == "h":
                print("Hold.")
                control.hold.set()
    finally:
        _READER["active"] = False
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _press(holder: dict, name: str) -> None:
    control = holder.get("control")
    if control is not None:
        getattr(control, name).set()


def _cut_motors(control: Control) -> None:
    print("Emergency.")
    _send_emergency(control.host)
    control.emergency.set()


def _send_emergency(host: str) -> None:
    try:
        from djitellopy.tello import client_socket

        if client_socket is not None:
            client_socket.sendto(b"emergency", (host, 8889))
    except Exception as ex:
        print(f"Emergency datagram failed: {ex}")


def _print_file(loaded: LoadedPath) -> None:
    print(f"File {loaded.source}  points {len(loaded.samples)}")
    if not loaded.samples:
        pass
    else:
        start, end = loaded.samples[0], loaded.samples[-1]
        print(
            f"Room start {start.pos[0]:.3f} {start.pos[1]:.3f} {start.pos[2]:.3f} m, "
            f"end {end.pos[0]:.3f} {end.pos[1]:.3f} {end.pos[2]:.3f} m, "
            f"duration {end.t - start.t:.2f} s."
        )
    for failure in loaded.file_failures:
        print(f"FILE: {failure}")


def _print_commands(loaded: LoadedPath, setup: RoomSetup, method: str) -> None:
    if method.upper() != "A" or setup.axis is None:
        print("Method A commands need the measured axis map. Method B sends rc from the path velocity.")
        return
    try:
        segments = build_segments(loaded.samples, setup.axis)
    except ValueError as ex:
        print(f"FILE: {ex}")
        return
    for segment in segments:
        print(segment.command(loaded.samples, setup.axis, 0.0))


def _room_row(sample: Sample) -> dict[str, float]:
    values = (sample.t, *sample.pos, *sample.vel)
    return {key: float(value) for key, value in zip(TRAJECTORY_COLUMNS, values, strict=True)}


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except WifiError as ex:
        print(ex)
        raise SystemExit(1)
