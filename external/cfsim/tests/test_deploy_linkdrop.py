"""audit-deploy M1: one dying radio link must not freeze the runner, the healthy drone's setpoints or the kill switch.

Built from audit/deploy_linkdrop.py: each drone is a REAL cflib 0.1.34 ``Crazyflie`` whose link is cflib's REAL
``RadioDriver`` + ``_RadioDriverThread`` (1-slot out queue, blocking ``send_packet``, 100 failed transactions before
``connection_lost``) on a fake dongle. Drone 0's dongle stops ACKing at ``t_dead`` (each failed transaction takes
3 ms: ARC retries + USB). Telemetry is injected into the links' TelemetryBuffer at 100 Hz (drone 0's stops at
t_dead). The real ``FlightRunner`` + ``CflibLink`` fly a constant hover policy on the wall clock.

Measured at the fake dongles (time a packet is ACKed):
  * the longest gap between drone 1's setpoint packets before its land command (healthy drone, should stay ~10 ms);
  * the time from a kill-switch trigger (from another thread, inside the freeze) to drone 1's e-stop packet.
``threaded_send=False`` reproduces the pre-fix behaviour (commands sent from the control loop) as a control.
No USB device is touched.
"""
import struct
import threading
import time

import numpy as np
import pytest

pytest.importorskip("cflib")

from cflib.crazyflie import Crazyflie, State                   # noqa: E402
from cflib.crtp.radiodriver import RadioDriver, _RadioDriverThread   # noqa: E402
from cflib.drivers.crazyradio import _radio_ack                # noqa: E402

from deploy.cflib_link import CflibLink                        # noqa: E402
from deploy.link import MonotonicClock                         # noqa: E402
from deploy.logblocks import encode_block, decode_block        # noqa: E402
from deploy.runner import FlightRunner, load_flight            # noqa: E402
from deploy.safety import KillSwitch                           # noqa: E402
from deploy.targets import TargetSchedule                      # noqa: E402

FAIL_S = 0.003


class FakeDongle:
    """Answers each transaction in 1 ms while alive; after ``dead_at`` (perf_counter) every one fails in FAIL_S."""
    version = 99.0

    def __init__(self):
        self.dead_at = None
        self.rx = []                                          # (perf time, port, channel, payload) ACKed packets

    def send_packet(self, data):
        a = _radio_ack()
        now = time.perf_counter()
        if self.dead_at is None or now < self.dead_at:
            time.sleep(0.001)
            a.ack, a.retry = True, 0
            d = tuple(data)
            a.data = d if d == (0xff, 0x05, 0x01) else (0xff,)
            if len(d) > 1 and d[0] != 0xff:
                self.rx.append((time.perf_counter(), (d[0] >> 4) & 0xF, d[0] & 0x3, bytes(d[1:])))
        else:
            time.sleep(FAIL_S)
            a.ack, a.retry = False, 3
        return a

    def close(self):
        pass


class NoLogLink(CflibLink):
    def _start_logs(self):                    # telemetry is injected by the test
        pass


class _SCF:
    def __init__(self, cf):
        self.cf = cf

    def open_link(self):
        pass

    def close_link(self):
        pass


def make_drone(i, clock, threaded):
    dongle = FakeDongle()
    cf = Crazyflie(rw_cache=None)
    rd = RadioDriver()
    rd._radio = dongle
    import queue
    rd.in_queue, rd.out_queue = queue.Queue(), queue.Queue(1)
    rd.link_error_callback = cf._link_error_cb
    rd._thread = _RadioDriverThread(dongle, rd.in_queue, rd.out_queue, None, cf._link_error_cb, rd, None)
    rd._thread.start()
    cf.link = rd
    cf.link_uri = f"radio://0/80/2M/E7E7E7E70{i + 1}"
    cf.state = State.SETUP_FINISHED
    cf.platform._protocolVersion = 12          # crtp.h L33 @ 2026.08 (normally read at connect)
    L = NoLogLink(cf.link_uri, name=f"cf{i}", clock=clock, scf_factory=lambda uri: _SCF(cf), threaded_send=threaded)
    return L, dongle


class Hover:
    """Constant hover command; metadata so the runner accepts it."""
    metadata = {"firmware": "2026.08", "cmd_hz": 100}

    def reset(self, mask=None):
        pass

    def act(self, log, target):
        return np.tile([0.0, 0.0, 0.0, 38000.0], (len(log), 1))


def feed(links, stop, dead_at):
    blk = links[0].obs_blocks[0]
    obs = np.array([0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3.9])
    vals = decode_block(blk, encode_block(blk, obs, {}))
    k = 0
    t0 = time.perf_counter()
    while not stop.is_set():
        k += 1
        while time.perf_counter() < t0 + k * 0.01:
            time.sleep(0.0005)
        for i, L in enumerate(links):
            if i == 0 and dead_at[0] is not None and time.perf_counter() >= dead_at[0]:
                continue
            L._on_block(blk.name, (1000 + 10 * k) & 0xFFFFFF, vals)


def fly(tmp_path, threaded, kill_after=None, t_dead_s=0.6, flight_s=1.5):
    clock = MonotonicClock()
    (L0, d0), (L1, d1) = make_drone(0, clock, threaded), make_drone(1, clock, threaded)
    links = [L0, L1]
    stop = threading.Event()
    dead_at = [None]
    feeder = threading.Thread(target=feed, args=(links, stop, dead_at), daemon=True)
    feeder.start()
    kill = KillSwitch()
    t_kill = []

    def die_and_kill():
        time.sleep(t_dead_s)
        dead_at[0] = d0.dead_at = time.perf_counter()
        if kill_after is not None:
            time.sleep(kill_after)
            t_kill.append(time.perf_counter())
            kill.trigger("test kill (keyboard thread)")
    r = FlightRunner(links, Hover(), TargetSchedule([(0, (0, 0, 0.5))], 2), clock=clock,
                     takeoff_xy=[[0, -0.6], [0, 0.6]], out_dir=tmp_path, takeoff="policy", preflight=False,
                     reset_estimator=False, fallback=None, flight_time_s=flight_s, land_duration=0.5,
                     kill_switch=kill, tail_s=0.2)
    th = threading.Thread(target=die_and_kill, daemon=True)
    clock.sleep_until(clock.now() + 0.1)                      # telemetry flowing before the runner starts
    th.start()
    res = r.run()
    stop.set()
    return res, d0, d1, t_kill


def setpoint_gap(d1, t_from):
    """Longest gap between drone 1's setpoint packets (port 3) after t_from, up to its first HL/e-stop packet."""
    end = min([t for t, p, c, _ in d1.rx if p in (8, 9)] or [np.inf])
    ts = np.array([t for t, p, c, _ in d1.rx if p == 3 and t_from <= t < end])
    return float(np.max(np.diff(ts))), ts


def test_dead_link_does_not_freeze_the_healthy_drone(tmp_path):
    res, d0, d1, _ = fly(tmp_path, threaded=True)
    gap, ts = setpoint_gap(d1, d0.dead_at - 0.3)
    # typical 11-13 ms; 60 ms tolerates scheduler noise on a loaded machine and is far below the 270-550 ms freeze
    assert len(ts) > 30 and gap < 0.060, f"healthy drone's longest setpoint gap {gap * 1e3:.0f} ms"
    a, m = load_flight(res.dir)
    kinds = [(e["drone"], e["kind"], e["action"]) for e in m["events"] if e["kind"] != "info"]
    # stale fires 0.1 s after the telemetry stops and the peer lands at once (not after the cflib freeze)
    stale = [e for e in m["events"] if e["kind"] == "stale" and e["drone"] == 0][0]
    assert (0, "stale", "land") in kinds and (1, "peer", "land") in kinds
    # the loop kept its schedule through the freeze
    assert res.stats["overruns"] == 0 and res.stats["lateness_s"]["p100"] < 0.02
    # cflib then declares the link lost: drone 0 becomes "lost"
    assert any(k[0] == 0 and k[1] == "link_lost" for k in kinds) and res.final_phase[0] == "lost"
    lost_t = [e["t"] for e in m["events"] if e["kind"] == "link_lost"][0]
    assert 0.25 < lost_t - (stale["t"] - 0.1) < 1.0
    # the blocked sends show up in the log
    assert m["stats"]["send_busy_s"]["p100"] > 0.1 and any(k[1] == "link_slow" for k in kinds)
    assert res.final_phase[1] == "landed"
    print(f"\nthreaded: healthy-drone setpoint gap max {gap * 1e3:.1f} ms; link lost "
          f"{lost_t - (stale['t'] - 0.1):.3f} s after the drone died")


def test_control_unthreaded_sends_freeze_the_loop(tmp_path):
    """Control for the measurement: sends from the loop thread (the pre-fix runner) freeze the healthy drone."""
    res, d0, d1, _ = fly(tmp_path, threaded=False)
    gap, _ = setpoint_gap(d1, d0.dead_at - 0.3)
    assert gap > 0.2, f"expected the cflib freeze to show, got {gap * 1e3:.0f} ms"
    print(f"\nunthreaded (pre-fix): healthy-drone setpoint gap max {gap * 1e3:.0f} ms")


@pytest.mark.parametrize("threaded", [True, False])
def test_kill_reaches_healthy_drone_during_the_freeze(tmp_path, threaded):
    """Kill 40 ms after drone 0 died (cflib still retrying): drone 1's e-stop must go out at once, from the kill
    switch's own thread, whatever the control loop is doing."""
    res, d0, d1, t_kill = fly(tmp_path, threaded=threaded, kill_after=0.04, flight_s=3.0)
    est = [t for t, p, c, data in d1.rx if p == 9 and c == 1 and data[:1] == b"\x03"]
    assert est, "no e-stop reached the healthy drone"
    lat = est[0] - t_kill[0]
    assert lat < 0.030, f"kill -> healthy e-stop {lat * 1e3:.1f} ms"
    assert res.final_phase[1] == "estopped"
    after = [p for t, p, c, _ in d1.rx if t > est[0]]
    assert all(p == 9 for p in after), "only e-stop packets after the kill"
    print(f"\nthreaded={threaded}: kill -> healthy drone e-stop {lat * 1e3:.1f} ms")


def test_mailbox_coalesces_setpoints_but_keeps_commands():
    from deploy.link import MailboxSender
    gate = threading.Event()
    got = []

    def send(x):
        if x == "block":
            gate.wait(1.0)
        got.append(x)
    s = MailboxSender("t")
    s.put("other", send, "block")
    time.sleep(0.02)
    assert s.busy_for() > 0.01
    for k in range(5):
        s.put("setpoint", send, f"sp{k}", coalesce=True)
    s.put("hl_land", send, "land")
    s.put("notify", send, "notify")
    gate.set()
    assert s.flush(1.0)
    assert got == ["block", "sp4", "land", "notify"] and s.n_coalesced == 4
    s.put("setpoint", send, "x", coalesce=True)
    s.close()
    assert struct.calcsize("<B") == 1
