"""Packet budget for N drones on one Crazyradio PA and a macOS loop-timing measurement.

    .venv/bin/python -m deploy.budget                 # budget table + 10 s loop-timing measurement
    .venv/bin/python -m deploy.budget --seconds 30 --load    # with a CPU hog thread (other work on the laptop)

The loop measurement runs the real ``FlightRunner`` scheduling primitives (``MonotonicClock`` +
``precise_sleep_until``) with the real policy (expert or MLP) for 2 drones and a fake link whose
``send_setpoint`` costs what cflib's costs on the laptop side (packing + a queue put), so it measures exactly
the laptop part of the hardware loop: wake-up lateness, period jitter, policy time. The radio part is not
measurable without the dongle (docs/deploy.md "Packet budget").
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time

import numpy as np

from .link import MonotonicClock
from .logblocks import packet_budget


def budget_table():
    rows = []
    for n, hz, blocks in ((1, 100, 1), (2, 100, 1), (2, 100, 2), (2, 50, 1), (2, 100, 3)):
        for cap, pen in ((1000.0, 0.6), (1000.0, 0.5), (800.0, 0.5)):
            b = packet_budget(n, hz, hz, blocks, cap, pen)
            rows.append(b | {"radio_tx_per_s": cap, "switch_penalty": pen})
    return rows


def measure_loop(seconds=10.0, rate=100.0, policy="expert", load=False, switch_interval=None):
    """load: False | "hog" (2 pure-Python spinning threads: worst case for the GIL) | "cflib" (emulates cflib's
    radio threads: 2 link threads polling continuously through one shared radio thread with ~0.8 ms of GIL-free
    'USB' time per transaction, crtp/radiodriver.py). switch_interval: sys.setswitchinterval for the run."""
    import sys
    old_si = sys.getswitchinterval()
    if switch_interval:
        sys.setswitchinterval(switch_interval)
    from cfsim.deploy import to_send_setpoint
    n = 2
    if policy == "expert":
        from runtime.expert import PositionExpert
        pol = PositionExpert(n, hz=rate)
    else:
        from runtime.mlp import MLPPolicy
        pol = MLPPolicy.load(policy, n)
    try:
        from cflib.crazyflie.commander import Commander
        from cflib.crtp.crtpstack import CRTPPacket   # noqa: F401
    except Exception:
        Commander = None
    q = queue.Queue(1)                                  # cflib radiodriver out_queue size 1

    class FakeCf:
        def send_packet(self, pk):
            try:
                q.put_nowait(pk)
            except queue.Full:
                q.get_nowait()
                q.put_nowait(pk)

    stop = threading.Event()

    def drain():                                        # stands in for the radio thread
        while not stop.is_set():
            try:
                q.get(timeout=0.01)
            except queue.Empty:
                pass

    def hog():
        x = 0
        while not stop.is_set():
            x += 1

    radio_q = queue.Queue()
    tx = [0]

    def radio():                                        # _SharedRadio.run: one USB transaction at a time
        while not stop.is_set():
            try:
                rq = radio_q.get(timeout=0.01)
            except queue.Empty:
                continue
            time.sleep(0.0008)                          # GIL released during the libusb transfer
            tx[0] += 1
            rq.put(b"ack")

    def link_thread():                                  # _RadioDriverThread.run: continuous polling
        rq = queue.Queue()
        while not stop.is_set():
            radio_q.put(rq)
            rq.get()
            bytearray(b"\xff" * 31)                     # packet handling in Python

    ths = [threading.Thread(target=drain, daemon=True)]
    if load == "hog" or load is True:
        ths += [threading.Thread(target=hog, daemon=True) for _ in range(2)]
    elif load == "cflib":
        ths += [threading.Thread(target=radio, daemon=True)] + [threading.Thread(target=link_thread, daemon=True)
                                                               for _ in range(2)]
    [t.start() for t in ths]
    com = Commander(FakeCf()) if Commander else None
    clk = MonotonicClock()
    dt = 1.0 / rate
    log = np.tile(np.array([0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3.9]), (n, 1))
    tgt = np.tile([0.0, 0.0, 0.5], (n, 1))
    late, pdt, sdt, wake = [], [], [], []
    t0 = clk.now()
    k = 0
    while clk.now() - t0 < seconds:
        k += 1
        lt = clk.sleep_until(t0 + k * dt)
        wake.append(clk.now())
        late.append(lt)
        tp = time.perf_counter()
        a = pol.act(log + np.random.normal(0, 1e-3, log.shape), tgt)
        pdt.append(time.perf_counter() - tp)
        ts = time.perf_counter()
        for i in range(n):
            args = to_send_setpoint(a[i])
            if com is not None:
                com.send_setpoint(*args)
        sdt.append(time.perf_counter() - ts)
    stop.set()
    sys.setswitchinterval(old_si)
    p = lambda x: {f"p{q}": round(float(np.percentile(np.asarray(x) * 1e3, q)), 4) for q in (50, 95, 99, 100)}  # noqa
    return {"seconds": seconds, "rate_hz": rate, "policy": policy, "load": load, "steps": k,
            "lateness_ms": p(late), "period_ms": p(np.diff(wake)), "policy_ms": p(pdt), "send2_ms": p(sdt),
            "missed_periods": int(np.sum(np.asarray(late) > dt)), "switch_interval": switch_interval,
            "radio_tx_per_s": tx[0] / seconds if load == "cflib" else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--policy", default="expert")
    ap.add_argument("--load", choices=("none", "hog", "cflib"), default="none")
    ap.add_argument("--switch-interval", type=float, default=None, help="sys.setswitchinterval [s]")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    print("Packet budget (one Crazyradio PA; transactions = radio round trips; capacity assumptions in "
          "logblocks.packet_budget):")
    print(f"{'N':>2} {'Hz':>4} {'blk':>3} {'cap/s':>6} {'pen':>4} {'up/s':>5} {'down/s':>6} {'min tx/s':>8} "
          f"{'util':>5} {'poll ms':>7} {'spare':>5}")
    rows = budget_table()
    for b in rows:
        print(f"{b['n_drones']:>2} {b['cmd_hz']:>4.0f} {b['n_log_blocks']:>3} {b['capacity_tx_s']:>6.0f} "
              f"{b['switch_penalty']:>4.1f} {b['uplink_pkt_s']:>5.0f} {b['downlink_pkt_s']:>6.0f} "
              f"{b['min_transactions_s']:>8.0f} {b['utilisation']:>5.2f} {b['poll_interval_ms']:>7.2f} "
              f"{b['spare_polls_per_sample']:>5.1f}")
    print(f"\nLoop timing ({a.seconds} s at {a.rate} Hz, 2 drones, policy {a.policy}, load={a.load}) ...", flush=True)
    m = measure_loop(a.seconds, a.rate, a.policy, False if a.load == "none" else a.load, a.switch_interval)
    print(json.dumps(m, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"budget": rows, "loop": m}, f, indent=1)


if __name__ == "__main__":
    main()
