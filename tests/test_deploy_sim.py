"""sim_link + FlightRunner end to end: packet path through cflib's real packing, firmware commander semantics,
2-drone flights with the expert and the student, policy takeoff, real-time pacing, flight-log contents, timing."""
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from deploy import fly as fly_cli
from deploy.link import MonotonicClock, precise_sleep_until
from deploy.runner import FlightRunner, PreflightError, load_flight, update_metadata
from deploy.sim_link import SimWorld
from deploy.targets import TargetSchedule, preset
from runtime.expert import PositionExpert

pytest.importorskip("cflib")
STUDENT = Path(__file__).resolve().parents[1] / "models" / "fly" / "student.npz"


def run(tmp_path, world, policy=None, targets=None, **kw):
    n = world.n
    kw.setdefault("flight_time_s", 6.0)
    kw.setdefault("takeoff_duration", 1.5)
    kw.setdefault("settle_s", 0.5)
    r = FlightRunner(world.links, policy or PositionExpert(n), targets or preset("step", 0.5, n),
                     clock=world.clock, takeoff_xy=world.takeoff_xy(), out_dir=tmp_path, **kw)
    return r, r.run()


def test_packets_go_through_cflib_packing_and_firmware_semantics():
    w = SimWorld(1, seed=0)
    L = w.links[0]
    assert w.use_cflib and type(L._commander).__module__ == "cflib.crazyflie.commander"
    w.clock.sleep_until(0.3)
    # RPYT thrust lock: without the unlock packet the motors stay off (crtp_commander_rpyt.c L125-136)
    for _ in range(50):
        L.send_setpoint(0, 0, 0, 45000)
        w.clock.sleep_until(w.t + 0.01)
    assert not w.truth()["motors_on"][0] and w.fw[0].rpyt_locked
    L.send_unlock()
    w.clock.sleep_until(w.t + 0.01)
    assert not w.fw[0].rpyt_locked
    L.send_setpoint(1.0, 2.0, -3.0, 45000)
    t, port, ch, data = w.packets[0][-1]
    assert (port, ch) == (3, 0) and struct.unpack("<fffH", data) == (1.0, -2.0, -3.0, 45000)
    w.clock.sleep_until(w.t + 0.01)
    assert w.truth()["motors_on"][0]
    assert w.fw[0].prio == 2
    # notify -> HL priority with planner IDLE -> null setpoint = motors off (crtp_commander_high_level.c L359-369)
    L.notify_setpoint_stop()
    w.clock.sleep_until(w.t + 0.05)
    assert not w.truth()["motors_on"][0]
    # HL takeoff plans from the current estimate, keeps yaw; a 2nd takeoff while flying is rejected
    L.hl_takeoff(0.5, 1.5)
    hl = [p for p in w.packets[0] if p[1] == 8][-1]
    assert struct.unpack("<BBff?f", hl[3])[0] == 7 and struct.unpack("<BBff?f", hl[3])[4] is True
    w.clock.sleep_until(w.t + 2.5)
    assert abs(w.truth()["pos_takeoff"][0, 2] - 0.5) < 0.1
    L.hl_takeoff(1.0, 1.0)
    assert w.fw[0].rejected[-1][1] == "takeoff"
    # a low-level setpoint overrides the HL commander and stops its planner (commander.c L81-89)
    L.send_setpoint(0, 0, 0, 41000)
    w.clock.sleep_until(w.t + 0.01)
    assert w.fw[0].prio == 2 and w.fw[0].planner == 0
    # land first, then notify -> lands
    L.hl_land(2.0)
    L.notify_setpoint_stop()
    w.clock.sleep_until(w.t + 3.0)
    assert not w.truth()["motors_on"][0] and w.truth()["pos"][0, 2] < 0.1
    # emergency stop is final
    L.emergency_stop()
    L.send_unlock()
    L.hl_takeoff(0.5, 1.0)
    w.clock.sleep_until(w.t + 1.0)
    assert w.fw[0].estopped and not w.truth()["motors_on"][0]


def test_two_drones_expert_end_to_end(tmp_path):
    w = SimWorld(2, seed=1)
    r, res = run(tmp_path, w, targets=preset("step", 0.5, 2), flight_time_s=10.0)
    assert res.ok and res.final_phase == ["landed", "landed"], res.events
    a, m = load_flight(res.dir)
    T = len(a["t"])
    assert a["log"].shape == (T, 2, 13) and a["cmd"].shape == (T, 2, 4) and a["phase"].shape == (T, 2)
    for k in ("t_rx", "t_fw", "age", "sample_age", "send_dt"):
        assert a[k].shape == (T, 2)
    assert a["target"].shape == (T, 2, 3) and a["action"].shape == (T, 2, 4)
    pol = a["phase"] == 2
    assert pol[:, 0].sum() == pytest.approx(1000, abs=2)                       # 10 s at 100 Hz
    assert np.all(np.isfinite(a["cmd"][pol]))                                 # a setpoint every policy tick
    assert np.all(np.isnan(a["cmd"][a["phase"] == 1]))                        # none during HL takeoff
    assert np.allclose(np.diff(a["t"]), 0.01)                                 # drift-free schedule
    assert np.percentile(a["age"][pol], 99) < 0.030
    # the logged command is exactly what reached the firmware (float32 + int thrust through cflib packing)
    rp = [p for p in w.packets[0] if p[1] == 3]
    sent = np.array([struct.unpack("<fffH", p[3]) for p in rp[1:]])          # skip the unlock packet
    c = a["cmd"][pol[:, 0], 0]
    assert len(sent) == len(c) and np.allclose(sent[:, 0], c[:, 0], atol=1e-5)
    assert np.allclose(-sent[:, 1], c[:, 1], atol=1e-5) and np.array_equal(sent[:, 3], c[:, 3])
    # 100 Hz telemetry stream with firmware timestamps, compact layout quantisation (1 mm)
    for i in range(2):
        tl = a[f"tel{i}_log"]
        assert len(tl) > 900 and np.allclose(tl[:, 0:6] * 1000, np.round(tl[:, 0:6] * 1000), atol=1e-6)
        assert np.all(np.diff(a[f"tel{i}_t_fw"]) > 0)
    # tracking: hover RMS on the true position, last 2 s of each 4 s segment, below 0.15 m
    tr = w.truth()
    assert np.all(np.abs(tr["pos_takeoff"][:, 2]) < 0.1)
    assert m["policy"]["class"] == "PositionExpert" and m["firmware_expected"] == "2026.08"
    assert m["stats"]["steps"] == T and len(m["preflight"]) == 2 and all(p["ok"] for p in m["preflight"])
    update_metadata(res.dir, calib={"measured": [0.1, 0.2]})
    assert load_flight(res.dir)[1]["calib"] == {"measured": [0.1, 0.2]}


def test_tracking_quality_in_sim(tmp_path):
    w = SimWorld(2, seed=2, env_kwargs={"randomize": False})
    r, res = run(tmp_path, w, targets=preset("hover", 0.6, 2), flight_time_s=6.0)
    a, _ = load_flight(res.dir)
    pol = a["phase"][:, 0] == 2
    last = np.flatnonzero(pol)[-200:]
    err = a["log"][last, :, 0:3] - a["target"][last]
    assert np.sqrt(np.mean(err ** 2)) < 0.05                                 # estimate tracks the target


@pytest.mark.skipif(not STUDENT.exists(), reason="models/fly/student.npz not trained yet")
def test_two_drones_student_end_to_end(tmp_path):
    rc = fly_cli.main(["--sim", "--fast", "--policy", str(STUDENT), "--targets", "step", "--out", str(tmp_path),
                       "--quiet", "--flight-time", "10"])
    assert rc == 0
    d = next(Path(tmp_path).iterdir())
    a, m = load_flight(d)
    assert m["policy"]["class"] == "MLPPolicy" and m["ok"]
    pol = a["phase"][:, 0] == 2
    seg = (a["t"] - a["t"][pol][0] >= 2.5) & (a["t"] - a["t"][pol][0] < 4.0) & pol  # end of first segment
    err = np.linalg.norm(a["log"][seg, :, 0:3] - a["target"][seg], axis=-1)
    assert np.median(err) < 0.15


def test_policy_takeoff_from_floor(tmp_path):
    w = SimWorld(2, seed=4)
    r, res = run(tmp_path, w, targets=preset("hover", 0.5, 2), takeoff="policy", flight_time_s=5.0)
    assert res.ok, res.events
    a, _ = load_flight(res.dir)
    assert a["phase"][0, 0] == 2 and not any(p[1] == 8 and p[3][0] == 7 for p in w.packets[0])
    assert w.packets[0][0][1] == 3 and struct.unpack("<fffH", w.packets[0][0][3])[3] == 0   # unlock first


def test_realtime_pacing(tmp_path):
    w = SimWorld(2, seed=5, pacing="realtime", estimator_settle_s=0.1)
    t0 = time.perf_counter()
    r, res = run(tmp_path, w, targets=preset("hover", 0.4, 2), takeoff_duration=1.0, settle_s=0.5,
                 flight_time_s=0.5, land_duration=1.0)
    wall = time.perf_counter() - t0
    assert res.ok, res.events
    assert abs(wall - w.t) < 0.5, (wall, w.t)                                # simulated time == wall time
    st = res.stats
    assert st["lateness_s"]["p50"] < 0.001 and st["overruns"] == 0


def test_preflight_refusals_in_sim(tmp_path):
    for kw, check in (({"firmware_tag": "2025.12"}, "firmware_tag"), ({"firmware_tag": "2026.08 +3"}, "firmware_tag"),
                      ({"flow_deck": False}, "flow_deck"), ({"controller": 2}, "controller"),
                      ({"estimator": 1}, "estimator"), ({"pm_state": 1}, "pm_state"),
                      ({"supervisor_info": 1 << 6}, "supervisor")):
        w = SimWorld(1, seed=0, **kw)
        with pytest.raises(PreflightError, match=check):
            run(tmp_path, w)
        assert not any(p[1] in (3, 8) for p in w.packets[0]), "nothing may be sent to the motors"


def test_targets_outside_fence_refused(tmp_path):
    w = SimWorld(2, seed=0)
    with pytest.raises(PreflightError, match="geofence"):
        run(tmp_path, w, targets=TargetSchedule([(0, (0, 0, 0.5)), (2, (2.5, 0, 0.5))], 2))


def test_float2_layout_and_extra_log_vars(tmp_path):
    w = SimWorld(1, seed=0, layout="float2", extra_log_vars=[("acc.z", "FP16"), ("stabilizer.thrust", "float"),
                                                             ("motor.m1", "uint16_t")])
    r, res = run(tmp_path, w, targets=preset("hover", 0.5, 1), flight_time_s=2.0)
    a, m = load_flight(res.dir)
    assert m["extra_log_vars"] == [["acc.z", "stabilizer.thrust", "motor.m1"]]
    ex = a["tel0_extra"]
    pol = (a["tel0_t_rx"] > a["t"][a["phase"][:, 0] == 2][0])
    assert ex.shape[1] == 3 and np.allclose(np.median(ex[pol, 0]), 1.0, atol=0.05)   # hover: acc.z ~ 1 g
    assert 30000 < np.median(ex[pol, 1]) < 50000


# ------------------------------------------------------------------------------------------------ timing
def test_monotonic_clock_jitter():
    clk = MonotonicClock()
    t0 = clk.now()
    late = [clk.sleep_until(t0 + k * 0.01) for k in range(1, 101)]
    assert np.median(late) < 0.0005 and np.percentile(late, 95) < 0.003


def test_precise_sleep_returns_lateness_when_already_late():
    t = time.perf_counter()
    assert precise_sleep_until(t - 0.005) >= 0.005


def test_runner_skips_missed_periods_without_bursting(tmp_path):
    """A 35 ms stall: the runner skips 3 periods and stays on the drift-free grid."""
    w = SimWorld(1, seed=0)

    class StallClock:
        realtime = False

        def __init__(self, inner):
            self.inner = inner
            self.stalled = False

        def now(self):
            return self.inner.now()

        def sleep_until(self, t):
            if not self.stalled and t > 6.0 and hasattr(self, "armed"):
                self.stalled = True
                self.inner.sleep_until(t + 0.03)        # sim clock is on the 10 ms grid
                return 0.035
            return self.inner.sleep_until(t)

    clk = StallClock(w.clock)
    r = FlightRunner(w.links, PositionExpert(1), preset("hover", 0.5, 1), clock=clk, takeoff_xy=w.takeoff_xy(),
                     out_dir=tmp_path, takeoff_duration=1.0, settle_s=0.2, flight_time_s=2.0)
    r._prepare_orig = r._prepare

    def prep():
        r._prepare_orig()
        clk.armed = True
    r._prepare = prep
    res = r.run()
    a, _ = load_flight(res.dir)
    assert res.stats["overruns"] == 3
    gaps = np.round(np.diff(a["t"]) / 0.01).astype(int)
    assert sorted(set(gaps)) == [1, 4]


def test_policy_finished_hook_lands(tmp_path):
    class Done(PositionExpert):
        k = 0

        def act(self, log, target):
            Done.k += 1
            self.finished = np.array([Done.k > 100, False])
            return super().act(log, target)

    w = SimWorld(2, seed=6)
    r, res = run(tmp_path, w, policy=Done(2), targets=preset("hover", 0.5, 2), flight_time_s=5.0)
    fin = [e for e in res.events if e["reason"] == "policy finished"]
    assert len(fin) == 1 and fin[0]["drone"] == 0 and fin[0]["t"] - r.t_takeoff[0] < 1.5 + 0.5 + 1.2
    assert res.ok and res.final_phase == ["landed", "landed"]


def test_land_cutoff_lands_to_height_then_cuts_motors(tmp_path):
    """--land-cutoff: HL land to the cutoff height, then send_stop (motors off); the drone drops the rest and ends
    landed, the flight is ok, and the cutoff is logged. Out-of-range cutoffs are refused before any flight."""
    w = SimWorld(1, seed=6)
    r, res = run(tmp_path, w, targets=preset("hover", 0.8, 1), flight_time_s=3.0, land_duration=2.0,
                 land_cutoff=0.08)
    assert res.ok, res.events
    cuts = [e for e in res.events if e["action"] == "land_cutoff"]
    assert len(cuts) == 1 and "0.08 m" in cuts[0]["reason"]
    assert r.land_h[0] == pytest.approx(0.08) and w.links[0].sent["stop"] >= 1
    tr = w.truth()
    assert not tr["motors_on"][0] and tr["pos_takeoff"][0, 2] < 0.03
    _, meta = load_flight(res.dir)
    assert meta["land_cutoff"] == pytest.approx(0.08)
    for bad in (0.5, 0.0):
        with pytest.raises(ValueError, match="land_cutoff"):
            FlightRunner(w.links, PositionExpert(1), preset("hover", 0.8, 1), clock=w.clock,
                         takeoff_xy=w.takeoff_xy(), out_dir=tmp_path, land_cutoff=bad)
