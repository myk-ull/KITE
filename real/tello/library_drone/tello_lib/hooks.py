"""djitellopy patches used by the drone project on Windows.

Install once before the first ``Tello()``. Keeps the video stream and UDP
receivers alive when Tello mixes binary packets or drops the link briefly.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

import numpy as np
from djitellopy import Tello
from djitellopy.tello import BackgroundFrameRead

Tello.LOGGER.setLevel(logging.WARNING)

_raw_sink_lock = threading.Lock()
_raw_sink: Callable[[np.ndarray], None] | None = None


def set_raw_frame_sink(sink: Callable[[np.ndarray], None] | None) -> None:
    global _raw_sink
    with _raw_sink_lock:
        _raw_sink = sink


def _publish_raw_frame(image: np.ndarray) -> None:
    with _raw_sink_lock:
        sink = _raw_sink
    if sink is not None:
        sink(image)


def install_hooks() -> None:
    _install_video_hooks()
    _install_response_hook()
    _install_state_hook()


def _install_video_hooks() -> None:
    if getattr(BackgroundFrameRead, "_library_drone_hooks", False):
        return

    original_init = BackgroundFrameRead.__init__

    def init(self, tello, address, with_queue=False, maxsize=32):
        if "overrun_nonfatal" not in str(address):
            address = f"{address}?overrun_nonfatal=1&fifo_size=5000"
        self._stream_error = None
        original_init(self, tello, address, with_queue, maxsize)

    def update_frame(self):
        try:
            for frame in self.container.decode(video=0):
                image = np.array(frame.to_image())
                self.frame = image
                _publish_raw_frame(image)
                if self.stopped:
                    break
        except Exception as ex:
            self._stream_error = ex
            if not self.stopped:
                Tello.LOGGER.error("Tello video decode stopped: %s", ex)
        finally:
            try:
                self.container.close()
            except Exception:
                pass

    BackgroundFrameRead.__init__ = init  # type: ignore[method-assign]
    BackgroundFrameRead.update_frame = update_frame  # type: ignore[method-assign]
    BackgroundFrameRead._library_drone_hooks = True  # type: ignore[attr-defined]


def _install_response_hook() -> None:
    if getattr(Tello, "_library_drone_response_hook", False):
        return
    import djitellopy.tello as tello_mod

    def udp_response_receiver() -> None:
        while True:
            try:
                data, address = tello_mod.client_socket.recvfrom(1024)
                address = address[0]
                if address not in tello_mod.drones:
                    continue
                try:
                    data.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                tello_mod.drones[address]["responses"].append(data)
            except OSError:
                time.sleep(0.05)
                continue
            except Exception as ex:
                Tello.LOGGER.error(ex)
                time.sleep(0.2)
                continue

    Tello.udp_response_receiver = staticmethod(udp_response_receiver)  # type: ignore[method-assign]
    Tello._library_drone_response_hook = True  # type: ignore[attr-defined]


def _install_state_hook() -> None:
    if getattr(Tello, "_library_drone_state_hook", False):
        return
    import socket

    import djitellopy.tello as tello_mod

    def udp_state_receiver() -> None:
        state_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        state_socket.bind(("", Tello.STATE_UDP_PORT))
        while True:
            try:
                data, address = state_socket.recvfrom(1024)
            except OSError:
                time.sleep(0.05)
                continue
            except Exception as ex:
                Tello.LOGGER.error(ex)
                time.sleep(0.2)
                continue
            arrived = time.monotonic()
            address = address[0]
            if address not in tello_mod.drones:
                continue
            try:
                text = data.decode("ASCII")
            except UnicodeDecodeError:
                continue
            fields = Tello.parse_state(text)
            peer = tello_mod.drones.get(address)
            if peer is None:
                continue
            peer["state"] = fields
            capture = peer.get("flight_log")
            if capture is not None:
                raw_fields = dict(item.split(":", 1) for item in text.strip().split(";") if ":" in item)
                payload = {"raw": text, "fields": raw_fields}
                drone = peer["flight_log_drone"]()
                if drone is not None:
                    payload["flying"] = bool(drone.is_flying)
                capture.record("state", payload, arrived)

    Tello.udp_state_receiver = staticmethod(udp_state_receiver)  # type: ignore[method-assign]
    Tello._library_drone_state_hook = True  # type: ignore[attr-defined]


def release_reader(reader) -> None:
    if reader is None:
        return
    reader.stopped = True
    container = getattr(reader, "container", None)
    if container is not None:
        try:
            container.close()
        except Exception:
            pass
    worker = getattr(reader, "worker", None)
    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        worker.join(timeout=2.0)
