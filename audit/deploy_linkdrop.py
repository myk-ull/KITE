"""audit-deploy: what one dead Crazyflie link does to the runner's single control thread, using cflib 0.1.34's REAL
radio driver code (RadioDriver.send_packet + _RadioDriverThread) on a fake dongle.

    .venv/bin/python audit/deploy_linkdrop.py

The fake dongle answers every transaction in 1 ms while the drone is alive; after t_dead every transaction fails
(no ACK) and takes ``fail_ms`` (ARC=3 retries x (ARD + air time) + USB; ~2-4 ms with the other drone's transactions
interleaved on the shared radio). The 'main thread' calls send_packet every 10 ms exactly like FlightRunner does for
one drone (send_setpoint -> Crazyflie.send_packet -> RadioDriver.send_packet). The link error callback emulates
Crazyflie._link_error_cb (link.close(); link = None -> later sends are no-ops).
Prints the longest blocking send_packet call (= how long the runner's loop -- and therefore the OTHER drone's
setpoints and the kill-switch poll -- is frozen) and when cflib declares the link lost.
"""
import os, sys, threading, time, queue
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cflib.crtp.radiodriver import RadioDriver, _RadioDriverThread
from cflib.crtp.crtpstack import CRTPPacket
from cflib.drivers.crazyradio import _radio_ack


class FakeRadio:
    version = 99.0

    def __init__(self, t_dead, fail_s):
        self.t0 = time.perf_counter(); self.t_dead = t_dead; self.fail_s = fail_s

    def send_packet(self, data):
        a = _radio_ack()
        if time.perf_counter() - self.t0 < self.t_dead:
            time.sleep(0.001); a.ack = True; a.retry = 0
            a.data = tuple(data) if tuple(data) == (0xff, 0x05, 0x01) else (0xff,)
        else:
            time.sleep(self.fail_s); a.ack = False; a.retry = 3
        return a

    def close(self):
        pass


def run(fail_ms, t_dead=0.3, t_end=3.0):
    rd = RadioDriver()
    rd._radio = FakeRadio(t_dead, fail_ms * 1e-3)
    rd.in_queue = queue.Queue(); rd.out_queue = queue.Queue(1)
    state = {"link": rd, "t_err": None}

    def err(msg):
        state["t_err"] = time.perf_counter() - rd._radio.t0
        l = state["link"]
        state["link"] = None
        l.close()
    rd.link_error_callback = err
    rd._thread = _RadioDriverThread(rd._radio, rd.in_queue, rd.out_queue, None, err, rd, None)
    rd._thread.start()
    t0 = rd._radio.t0
    worst, worst_at = 0.0, None
    k = 0
    while time.perf_counter() - t0 < t_end:
        k += 1
        while time.perf_counter() - t0 < k * 0.01:
            time.sleep(0.0005)
        l = state["link"]
        if l is None:
            continue                                   # Crazyflie.send_packet with link None: no-op
        pk = CRTPPacket(); pk.set_header(3, 0); pk.data = bytes(14)
        ts = time.perf_counter()
        l.send_packet(pk)
        d = time.perf_counter() - ts
        if d > worst:
            worst, worst_at = d, ts - t0
    return worst, worst_at, state["t_err"]


if __name__ == "__main__":
    for fail_ms in (2.0, 3.0, 4.0):
        w, at, te = run(fail_ms)
        print(f"failed transaction {fail_ms:.0f} ms: link declared lost {te - 0.3:.3f} s after the drone died; "
              f"longest blocking send_packet {w * 1e3:.0f} ms (starting t={at:.3f} s)", flush=True)
