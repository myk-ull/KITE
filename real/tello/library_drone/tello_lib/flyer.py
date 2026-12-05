"""Minimal Tello flyer: connect, takeoff, stick / velocity, land, camera.

Policy projects call ``set_velocity`` or ``set_rc`` from their own loop.
This package does not load neural policies.
"""

from __future__ import annotations

import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from djitellopy import Tello, TelloException

from .hooks import install_hooks, release_reader, set_raw_frame_sink
from .velocity import clamp_stick, rc_from_velocity
from .wifi import DRONE_HOST

STICK_PERIOD_S = 0.05
FRAME_WAIT_S = 12.0
LOG_LIMIT = 200
SDK_KEEPALIVE_S = 5.0

# Install djitellopy patches before any Tello() is created.
install_hooks()


@dataclass(frozen=True)
class DroneState:
    """Thread-safe snapshot for UI or a policy step."""

    connected: bool
    connecting: bool
    flying: bool
    busy: bool
    battery: int | None
    height_cm: float | None
    tof_cm: float | None
    pitch_deg: float | None
    roll_deg: float | None
    yaw_deg: float | None
    vgx: float | None
    vgy: float | None
    message: str
    output_log: tuple[str, ...] = ()
    command_log: tuple[str, ...] = ()


class TelloFlyer:
    """Owns one Tello link and a background stick sender.

    Typical use::

        flyer = TelloFlyer()
        flyer.connect()
        flyer.takeoff()
        flyer.set_velocity(0.0, 0.2, 0.0)  # body m/s: right, forward, up
        time.sleep(1.0)
        flyer.hover()
        flyer.land()
        flyer.disconnect()
    """

    def __init__(self, host: str = DRONE_HOST, stream_on_connect: bool = True) -> None:
        self.host = host.strip() or DRONE_HOST
        self.stream_on_connect = stream_on_connect
        self._lock = threading.Lock()
        self._io = threading.Lock()
        self._stop = threading.Event()
        self._drone: Tello | None = None
        self._reader = None
        self._channels = (0, 0, 0, 0)
        self._sticks_live = False
        self._connected = False
        self._connecting = False
        self._busy = False
        self._message = "Join the Tello Wi-Fi, then call connect()."
        self._output_log: deque[str] = deque(maxlen=LOG_LIMIT)
        self._command_log: deque[str] = deque(maxlen=LOG_LIMIT)
        self._last_rc = ""
        self._last_sdk = 0.0
        self._commands_paused = False
        self.command_observer: Callable[[float, str, str | None, float | None], None] | None = None
        self._thread = threading.Thread(target=self._loop, name="tello-flyer", daemon=True)
        self._thread.start()

    def __enter__(self) -> TelloFlyer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown()

    def state(self) -> DroneState:
        with self._lock:
            drone = self._drone
            connected = self._connected
            connecting = self._connecting
            busy = self._busy
            message = self._message
            output_log = tuple(self._output_log)
            command_log = tuple(self._command_log)
            flying = bool(drone is not None and drone.is_flying)
        battery = height = tof = pitch = roll = yaw = vgx = vgy = None
        if drone is not None and connected:
            try:
                packet = drone.get_current_state()
            except Exception:
                packet = {}
            battery = _optional_int(packet.get("bat"))
            height = _optional_float(packet.get("h"))
            tof = _optional_float(packet.get("tof"))
            pitch = _optional_float(packet.get("pitch"))
            roll = _optional_float(packet.get("roll"))
            yaw = _optional_float(packet.get("yaw"))
            vgx = _optional_float(packet.get("vgx"))
            vgy = _optional_float(packet.get("vgy"))
        return DroneState(
            connected=connected,
            connecting=connecting,
            flying=flying,
            busy=busy,
            battery=battery,
            height_cm=height,
            tof_cm=tof,
            pitch_deg=pitch,
            roll_deg=roll,
            yaw_deg=yaw,
            vgx=vgx,
            vgy=vgy,
            message=message,
            output_log=output_log,
            command_log=command_log,
        )

    def latest_state(self) -> tuple[float | None, str, dict[str, Any]]:
        """Arrival time (monotonic seconds), raw state line, and parsed fields.

        The arrival time is stamped in the state hook when the UDP datagram arrives.
        """
        with self._lock:
            drone = self._drone
            connected = self._connected
        if drone is None or not connected:
            return None, "", {}
        try:
            own = drone.get_own_udp_object()
        except Exception:
            return None, "", {}
        arrived = own.get("state_arrived_mono_s")
        raw = str(own.get("state_raw") or "")
        source = own.get("state") or {}
        fields = {key: value for key, value in dict(source).items() if not str(key).startswith("_")}
        return (float(arrived) if arrived is not None else None), raw, fields

    def message(self) -> str:
        with self._lock:
            return self._message

    def note(self, text: str) -> None:
        with self._lock:
            self._message = text

    def report(self, text: str) -> None:
        """Status line plus a row in the error / log pane."""
        with self._lock:
            self._message = text
            self._output_log.append(_log_line(text))

    def clear_output(self) -> None:
        with self._lock:
            self._output_log.clear()

    def clear_commands(self) -> None:
        with self._lock:
            self._command_log.clear()
            self._last_rc = ""

    def connect(self, host: str | None = None) -> None:
        """Open the UDP command link (and camera when stream_on_connect is True)."""
        target = (host or self.host).strip() or DRONE_HOST
        with self._lock:
            if self._connected or self._connecting:
                return
            self._connecting = True
            self._message = f"Connecting to {target}."
        drone = Tello(target)
        drone.TIME_BTW_RC_CONTROL_COMMANDS = STICK_PERIOD_S
        self._watch_commands(drone)
        try:
            own = drone.get_own_udp_object()
            own["responses"].clear()
            own["state"].clear()
        except Exception:
            pass
        try:
            with self._io:
                drone.connect()
                if self.stream_on_connect:
                    self._start_camera(drone)
            with self._lock:
                self._drone = drone
                self._connected = True
                self.host = target
                self._last_sdk = time.perf_counter()
                self._message = "Connected."
                self._output_log.append(_log_line(self._message))
        except Exception as ex:
            self._stop_camera()
            release_reader(getattr(drone, "background_frame_read", None))
            drone.background_frame_read = None
            drone.stream_on = False
            drone.is_flying = False
            try:
                drone.end()
            except Exception:
                pass
            with self._lock:
                self._message = f"Connect failed: {ex}"
                self._output_log.append(_log_line(self._message))
            raise
        finally:
            with self._lock:
                self._connecting = False

    def disconnect(self) -> None:
        """Close the link. Lands first if still flying."""
        with self._lock:
            if self._connecting:
                self._message = "Still connecting."
                return
            drone = self._drone
            if drone is None or not self._connected:
                self._message = "Not connected."
                return
            self._busy = True
            self._sticks_live = False
            self._channels = (0, 0, 0, 0)
            flying = bool(drone.is_flying)
            self._drone = None
            self._message = "Disconnecting."
        try:
            with self._io:
                drone.retry_count = 1
                try:
                    drone.send_rc_control(0, 0, 0, 0)
                except Exception:
                    pass
                if flying:
                    try:
                        drone.send_control_command("land", timeout=3)
                    except Exception:
                        _command_land(drone)
                drone.is_flying = False
                if drone.stream_on:
                    try:
                        drone.send_control_command("streamoff", timeout=2)
                    except Exception:
                        pass
                drone.stream_on = False
            self._stop_camera()
            release_reader(getattr(drone, "background_frame_read", None))
            drone.background_frame_read = None
            try:
                drone.end()
            except Exception:
                pass
        finally:
            with self._lock:
                self._reader = None
                self._connected = False
                self._connecting = False
                self._busy = False
                self._sticks_live = False
                self._message = "Disconnected."
                self._output_log.append(_log_line(self._message))

    def takeoff(self) -> None:
        drone = self._require_idle()
        with self._lock:
            self._message = "Taking off."
        try:
            with self._io:
                # Video can stay up after the Tello drops SDK mode (~15s without a
                # command). Re-enter SDK, then drop any stale "ok" before takeoff.
                self._enter_sdk(drone)
                drone.takeoff()
            with self._lock:
                self._sticks_live = True
                self._last_sdk = time.perf_counter()
                self._message = "Airborne."
                self._output_log.append(_log_line(self._message))
        except Exception as ex:
            text = _takeoff_failure(drone, ex)
            with self._lock:
                self._message = text
                self._output_log.append(_log_line(text))
            raise
        finally:
            with self._lock:
                self._busy = False

    def land(self) -> None:
        """Send land without waiting for OK. Use ``wait_until_landed`` if needed."""
        with self._lock:
            drone = self._drone
            if drone is None or not self._connected or self._busy:
                return
            if not drone.is_flying:
                self._message = "The aircraft is not flying."
                return
            self._busy = True
            self._sticks_live = False
            self._channels = (0, 0, 0, 0)
            self._message = "Landing."
        try:
            with self._io:
                try:
                    drone.send_rc_control(0, 0, 0, 0)
                except Exception:
                    pass
                _command_land(drone)
            with self._lock:
                self._message = "Landed."
                self._output_log.append(_log_line(self._message))
        except Exception as ex:
            with self._lock:
                self._message = f"Could not land: {ex}"
                self._output_log.append(_log_line(self._message))
            raise
        finally:
            with self._lock:
                self._busy = False
                drone = self._drone
                if drone is not None and drone.is_flying:
                    self._sticks_live = True

    def wait_until_landed(self, timeout_s: float = 12.0) -> None:
        deadline = time.perf_counter() + max(0.5, float(timeout_s))
        time.sleep(0.4)
        while time.perf_counter() < deadline:
            snap = self.state()
            if not snap.connected:
                return
            near_floor = (snap.height_cm is not None and snap.height_cm <= 20.0) or (
                snap.tof_cm is not None and snap.tof_cm < 40.0
            )
            if near_floor:
                time.sleep(0.8)
                return
            time.sleep(0.2)

    def emergency(self) -> None:
        """Cut the motors. The aircraft drops."""
        with self._lock:
            drone = self._drone
            self._sticks_live = False
            self._channels = (0, 0, 0, 0)
        if drone is None:
            return
        try:
            with self._io:
                drone.emergency()
            with self._lock:
                self._message = "Emergency stop. Motors are off."
                self._output_log.append(_log_line(self._message))
        except Exception as ex:
            with self._lock:
                self._message = f"Emergency stop failed: {ex}"
                self._output_log.append(_log_line(self._message))

    def set_rc(
        self,
        left_right: int,
        forward: int,
        up_down: int,
        yaw: int = 0,
    ) -> None:
        """Store stick values (-100..100). The background loop sends them."""
        with self._lock:
            self._channels = (
                clamp_stick(left_right),
                clamp_stick(forward),
                clamp_stick(up_down),
                clamp_stick(yaw),
            )

    def set_velocity(
        self,
        right_m_s: float,
        forward_m_s: float,
        up_m_s: float,
        yaw_rate: int = 0,
    ) -> None:
        """Body speeds in m/s (policy-style). Converted with the drone project's scale."""
        left_right, forward, up_down = rc_from_velocity(right_m_s, forward_m_s, up_m_s)
        self.set_rc(left_right, forward, up_down, yaw_rate)

    def hover(self) -> None:
        self.set_rc(0, 0, 0, 0)

    def frame(self):
        """Latest RGB frame as a numpy array, or None while the stream starts."""
        reader = self._reader
        if reader is None:
            return None
        try:
            image = reader.frame
        except Exception:
            return None
        if image is None or getattr(image, "size", 0) == 0:
            return None
        if image.shape[0] == 300 and image.shape[1] == 400 and int(image.max()) == 0:
            return None
        return image.copy()

    def set_raw_frame_sink(self, sink: Callable[[Any], None] | None) -> None:
        set_raw_frame_sink(sink)

    def run_control_loop(
        self,
        step: Callable[[DroneState, Any], tuple[float, float, float] | tuple[int, int, int, int] | None],
        hz: float = 10.0,
        stop_when: Callable[[DroneState], bool] | None = None,
        duration_s: float | None = None,
        use_velocity: bool = True,
    ) -> None:
        """Call ``step(state, frame)`` at ``hz`` and apply the returned command.

        Return either:
        - ``(right, forward, up)`` metres/second when ``use_velocity`` is True
        - ``(lr, forward, up, yaw)`` stick ints when ``use_velocity`` is False
        - ``None`` to hover / keep previous (treated as hover)

        Stops when ``stop_when(state)`` is True, ``duration_s`` elapses, or
        the aircraft is no longer flying.
        """
        period = 1.0 / max(1.0, float(hz))
        deadline = None if duration_s is None else time.perf_counter() + float(duration_s)
        while True:
            started = time.perf_counter()
            snap = self.state()
            if not snap.flying:
                self.hover()
                return
            if stop_when is not None and stop_when(snap):
                self.hover()
                return
            if deadline is not None and started >= deadline:
                self.hover()
                return
            command = step(snap, self.frame())
            if command is None:
                self.hover()
            elif use_velocity:
                if len(command) != 3:
                    raise ValueError("Velocity step must return (right, forward, up).")
                self.set_velocity(command[0], command[1], command[2])
            else:
                if len(command) != 4:
                    raise ValueError("RC step must return (lr, forward, up, yaw).")
                self.set_rc(command[0], command[1], command[2], command[3])
            elapsed = time.perf_counter() - started
            remaining = period - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def pause_commands(self, paused: bool) -> None:
        """Stop stick commands and the idle SDK query. Used to measure command loss."""
        with self._lock:
            self._commands_paused = bool(paused)
            if paused:
                self._sticks_live = False
                self._channels = (0, 0, 0, 0)
            else:
                drone = self._drone
                if drone is not None and drone.is_flying and not self._busy:
                    self._sticks_live = True

    def send_once(self, command: str, timeout: int | None = None) -> str:
        """Send one SDK command and return the reply text. Does not retry.

        A retry of a relative ``go`` would move the aircraft a second time.
        ``timeout`` is seconds. The default is djitellopy's ``RESPONSE_TIMEOUT``.
        """
        wait = int(Tello.RESPONSE_TIMEOUT if timeout is None else timeout)
        with self._lock:
            if self._commands_paused:
                raise RuntimeError("Commands are paused.")
            drone = self._drone
            if drone is None or not self._connected:
                raise RuntimeError("Not connected.")
            self._busy = True
        try:
            with self._io:
                return str(drone.send_command_with_return(command, timeout=wait))
        finally:
            with self._lock:
                self._busy = False

    def shutdown(self) -> None:
        """Stop the stick thread and disconnect."""
        try:
            if self.state().connected:
                self.disconnect()
        except Exception:
            pass
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._send_stick()
                self._keep_sdk()
            except Exception:
                pass
            self._stop.wait(STICK_PERIOD_S)

    def _keep_sdk(self) -> None:
        """Send SDK 'command' while sitting on the ground so takeoff still works."""
        now = time.perf_counter()
        with self._lock:
            if self._commands_paused or self._busy or not self._connected or self._connecting or self._sticks_live:
                return
            drone = self._drone
            if drone is None or drone.is_flying:
                return
            if now - self._last_sdk < SDK_KEEPALIVE_S:
                return
            self._last_sdk = now
        if not self._io.acquire(timeout=0.05):
            return
        try:
            with self._lock:
                if self._busy or self._drone is not drone or not self._connected:
                    return
            try:
                response = drone.send_command_with_return("command", timeout=2)
            except Exception as ex:
                self._record_output(f"SDK keepalive: {ex}")
                return
            if "ok" not in str(response).lower():
                self._record_output(f"SDK keepalive: {response}")
        finally:
            self._io.release()

    def _enter_sdk(self, drone: Tello) -> None:
        """Caller holds self._io. Confirm SDK mode and discard a leftover ok."""
        _drain_responses(drone)
        drone.send_command_with_return("command", timeout=3)
        time.sleep(0.15)
        _drain_responses(drone)

    def _watch_commands(self, drone: Tello) -> None:
        """Copy each SDK packet into the command log, and failures into output."""
        original_return = drone.send_command_with_return
        original_blind = drone.send_command_without_return
        drone._library_send_with_return = original_return  # type: ignore[attr-defined]

        def send_command_with_return(command: str, timeout: int = Tello.RESPONSE_TIMEOUT) -> str:
            sent = time.monotonic()
            self._record_command(f"> {command}")
            try:
                response = original_return(command, timeout=timeout)
            except Exception as ex:
                self._record_command(f"< {ex}")
                self._record_output(f"{command}: {ex}")
                self._observe(sent, command, str(ex), time.monotonic())
                raise
            text = str(response)
            self._record_command(f"< {text}")
            if "ok" not in text.lower() and not text.isdigit():
                self._record_output(f"{command}: {text}")
            self._observe(sent, command, text, time.monotonic())
            return response

        def send_command_without_return(command: str) -> None:
            sent = time.monotonic()
            if command.startswith("rc "):
                with self._lock:
                    changed = command != self._last_rc
                    self._last_rc = command
                if changed:
                    self._record_command(f"> {command}")
            else:
                self._record_command(f"> {command}")
            self._observe(sent, command, None, None)
            return original_blind(command)

        drone.send_command_with_return = send_command_with_return  # type: ignore[method-assign]
        drone.send_command_without_return = send_command_without_return  # type: ignore[method-assign]

    def _observe(self, sent: float, command: str, reply: str | None, replied: float | None) -> None:
        observer = self.command_observer
        if observer is None:
            return
        try:
            observer(sent, command, reply, replied)
        except Exception:
            pass

    def _record_command(self, text: str) -> None:
        with self._lock:
            self._command_log.append(_log_line(text))

    def _record_output(self, text: str) -> None:
        with self._lock:
            self._output_log.append(_log_line(text))

    def _send_stick(self) -> None:
        with self._lock:
            if self._commands_paused or not self._sticks_live or self._busy:
                return
            drone = self._drone
            channels = self._channels
            flying = drone is not None and drone.is_flying
        if drone is None or not flying:
            return
        with self._io:
            with self._lock:
                if not self._sticks_live or self._busy or self._drone is not drone:
                    return
            drone.send_rc_control(*channels)

    def _require_idle(self) -> Tello:
        with self._lock:
            drone = self._drone
            if drone is None or not self._connected:
                self._message = "Takeoff was not sent. Connect before takeoff."
                self._output_log.append(_log_line(self._message))
                self._command_log.append(_log_line("> takeoff"))
                self._command_log.append(_log_line("< not sent"))
                raise RuntimeError(self._message)
            if self._busy or drone.is_flying:
                self._message = "Takeoff was not sent. The aircraft is already busy or flying."
                self._output_log.append(_log_line(self._message))
                self._command_log.append(_log_line("> takeoff"))
                self._command_log.append(_log_line("< not sent"))
                raise RuntimeError(self._message)
            self._busy = True
            return drone

    def _start_camera(self, drone: Tello) -> None:
        self._stop_camera()
        release_reader(getattr(drone, "background_frame_read", None))
        drone.background_frame_read = None
        Tello.FRAME_GRAB_TIMEOUT = FRAME_WAIT_S
        port = int(drone.vs_udp_port)
        _wait_until_udp_free(port, 2.0)
        box: dict = {}

        def open_reader() -> None:
            try:
                box["reader"] = drone.get_frame_read()
            except Exception as ex:
                box["error"] = ex

        opener = threading.Thread(target=open_reader, name="tello-camera", daemon=True)
        opener.start()
        _wait_for_udp(port, 3.0)
        try:
            drone.streamon()
        except TelloException as ex:
            with self._lock:
                self._message = f"streamon failed: {ex}"
                self._output_log.append(_log_line(self._message))
            self._abandon_camera(drone, box, opener)
            return
        opener.join(timeout=FRAME_WAIT_S + 2)
        reader = box.get("reader")
        if reader is None:
            self._abandon_camera(drone, box, opener)
            with self._lock:
                self._message = f"Camera failed: {box.get('error', 'timed out')}"
                self._output_log.append(_log_line(self._message))
            return
        self._reader = reader

    def _abandon_camera(self, drone: Tello, box: dict, opener: threading.Thread) -> None:
        deadline = time.perf_counter() + 2.0
        while opener.is_alive() and time.perf_counter() < deadline:
            reader = box.get("reader") or getattr(drone, "background_frame_read", None)
            if reader is not None:
                release_reader(reader)
                break
            time.sleep(0.05)
        opener.join(timeout=1.0)
        release_reader(box.get("reader") or getattr(drone, "background_frame_read", None))
        drone.background_frame_read = None

    def _stop_camera(self) -> None:
        reader = self._reader
        self._reader = None
        release_reader(reader)


def _log_line(text: str) -> str:
    return f"{time.strftime('%H:%M:%S')}  {text}"


def _drain_responses(drone: Tello) -> None:
    try:
        drone.get_own_udp_object()["responses"].clear()
    except Exception:
        pass


def _takeoff_failure(drone: Tello, error: Exception) -> str:
    """Add the state packet to a takeoff refusal. The exception alone does not say why."""
    try:
        state = drone.get_current_state() or {}
    except Exception:
        state = {}
    parts: list[str] = []
    battery = state.get("bat")
    pitch = state.get("pitch")
    roll = state.get("roll")
    tof = state.get("tof")
    if battery is not None:
        parts.append(f"battery {battery}%")
    if pitch is not None and roll is not None:
        parts.append(f"pitch {pitch} roll {roll}")
    if tof is not None:
        parts.append(f"tof {tof} cm")
    detail = f" {', '.join(parts)}." if parts else ""
    return f"Takeoff failed: {error}.{detail}"


def _command_land(drone: Tello) -> None:
    drone.send_command_without_return("land")
    drone.is_flying = False


def _optional_float(value: object) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: object) -> int | None:
    number = _optional_float(value)
    return None if number is None else int(number)


def _wait_until_udp_free(port: int, seconds: float) -> bool:
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        if not _udp_open(port):
            return True
        time.sleep(0.05)
    return not _udp_open(port)


def _wait_for_udp(port: int, seconds: float) -> bool:
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        if _udp_open(port):
            return True
        time.sleep(0.05)
    return _udp_open(port)


def _udp_open(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("", port))
        return False
    except OSError:
        return True
    finally:
        sock.close()
