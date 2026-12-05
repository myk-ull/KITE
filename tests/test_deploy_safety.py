"""Every safety trigger fires in sim_link through the real FlightRunner and the drones end landed/stopped."""
import numpy as np
import pytest

from deploy.runner import ESTOPPED, LANDED, POLICY, STOPPED, FlightRunner, load_flight
from deploy.safety import RoomConfig, SafetyConfig, TimedKill, tilt_deg
from deploy.sim_link import SimWorld
from deploy.targets import TargetSchedule
from runtime.expert import PositionExpert

pytest.importorskip("cflib")


class Wrap:
    """Policy wrapper: after ``after`` act() calls, modify drone ``i``'s action with ``fn``."""

    def __init__(self, n, after, i, fn):
        self.p = PositionExpert(n)
        self.expert = self.p                      # runner reads {firmware, cmd_hz} from it (policy metadata, M4)
        self.k = 0
        self.after, self.i, self.fn = after, i, fn

    def reset(self, mask=None):
        self.p.reset(mask)

    def act(self, log, target):
        a = self.p.act(log, target)
        self.k += 1
        if self.k > self.after:
            a[self.i] = self.fn(a[self.i])
        return a


class Hook(PositionExpert):
    """Expert that runs ``fn()`` once after ``after`` act() calls (fault injection relative to the policy start)."""

    def __init__(self, n, after, fn):
        super().__init__(n)
        self.k, self.after, self.fn = 0, after, fn

    def act(self, log, target):
        self.k += 1
        if self.k == self.after:
            self.fn()
        return super().act(log, target)


def fly(tmp_path, world, policy=None, targets=None, **kw):
    n = world.n
    policy = policy or PositionExpert(n)
    targets = targets or TargetSchedule([(0, (0, 0, 0.5))], n)
    kw.setdefault("flight_time_s", 6.0)
    r = FlightRunner(world.links, policy, targets, clock=world.clock, takeoff_xy=world.takeoff_xy(),
                     out_dir=tmp_path, takeoff_duration=1.5, settle_s=0.5, **kw)
    res = r.run()
    return r, res


def kinds(res, drone=None):
    return [(e["kind"], e["action"]) for e in res.events if e["kind"] != "info" and (drone is None or
                                                                                   e["drone"] == drone)]


def assert_down(world, i):
    tr = world.truth()
    assert not tr["motors_on"][i], f"drone {i} motors still on"
    assert tr["pos"][i, 2] < 0.1 or tr["finished"][i], f"drone {i} not on the floor: {tr['pos'][i]}"


@pytest.fixture
def world():
    return SimWorld(2, seed=3, pacing="fast")


def test_nominal_two_drone_flight_lands(tmp_path, world):
    r, res = fly(tmp_path, world)
    assert res.ok, res.events
    assert res.final_phase == ["landed", "landed"]
    for i in range(2):
        assert_down(world, i)


def test_kill_switch_estops_both(tmp_path, world):
    r, res = fly(tmp_path, world, kill_switch=TimedKill(3.0))
    assert kinds(res) == [("kill", "estop"), ("kill", "estop")]
    assert res.final_phase == ["estopped", "estopped"]
    assert all(fc.estopped for fc in world.fw)
    for i in range(2):
        assert_down(world, i)
        t_e = min(t for t, w in world.fw[i].log if w == "estop")
        after = [p for p in world.packets[i] if p[0] > t_e]
        assert after and all(p[1] == 9 for p in after), "only emergency-stop packets after the kill"
    a, m = load_flight(res.dir)
    kill_ev = [e for e in m["events"] if e["kind"] == "kill"]
    assert len(kill_ev) == 2 and kill_ev[0]["reason"].startswith("timed kill")
    assert (a["event_code"] > 0).sum() == 2


def test_ctrl_c_estops(tmp_path, world):
    class Boom(PositionExpert):
        k = 0

        def act(self, log, target):
            Boom.k += 1
            if Boom.k == 100:
                raise KeyboardInterrupt
            return super().act(log, target)

    r, res = fly(tmp_path, world, policy=Boom(2))
    assert res.final_phase == ["estopped", "estopped"] and kinds(res)[0] == ("kill", "estop")


def test_geofence_lands_and_peer_lands(tmp_path, world):
    pol = Wrap(2, 50, 0, lambda a: np.array([0.0, 8.0, 0.0, a[3]]))     # hold 8 deg pitch -> accelerates +x
    r, res = fly(tmp_path, world, policy=pol, flight_time_s=10.0)
    assert ("geofence", "land") in kinds(res, 0)
    assert ("peer", "land") in kinds(res, 1)
    assert res.final_phase == ["landed", "landed"]
    for i in range(2):
        assert_down(world, i)
    a, m = load_flight(res.dir)
    # no low-level setpoint after the HL land command (that would cancel the landing: commander.c L86-88)
    for i in range(2):
        t_land = min(t for t, w in world.fw[i].log if w == "land")
        assert not [p for p in world.packets[i] if p[0] > t_land and p[1] == 3]


def test_tilt_stops_motors(tmp_path, world):
    pol = Wrap(2, 60, 0, lambda a: np.array([60.0, 0.0, 0.0, a[3]]))
    r, res = fly(tmp_path, world, policy=pol)
    assert ("tilt", "stop") in kinds(res, 0)
    assert res.final_phase[0] == "stopped" and res.final_phase[1] == "landed"
    assert any(w == "stop" for _, w in world.fw[0].log)
    for i in range(2):
        assert_down(world, i)


def test_stale_telemetry_lands_at_once(tmp_path, world):
    """m9: stale telemetry -> HL land immediately (on-board estimate), no open-loop hold-level; the peer lands."""
    t_fault = []
    pol = Hook(2, 150, lambda: (t_fault.append(world.t), world.faults[0].update(telemetry_loss_after=world.t)))
    r, res = fly(tmp_path, world, policy=pol)
    k0 = kinds(res, 0)
    assert k0[0] == ("stale", "land") and ("peer", "land") in kinds(res, 1)
    ev = [e for e in res.events if e["kind"] == "stale"][0]
    assert ev["t"] - t_fault[0] < r.safety.stale_s + 0.05
    a, m = load_flight(res.dir)
    assert not (a["phase"] == 3).any()                                # no hold-level phase
    t_land = min(t for t, w in world.fw[0].log if w == "land")
    assert t_land - ev["t"] < 0.02
    assert res.final_phase == ["landed", "landed"]
    for i in range(2):
        assert_down(world, i)


def test_stale_hold_is_capped():
    lo, hi = RoomConfig().fence_for([[0, 0]])
    with pytest.raises(ValueError):
        SafetyConfig(fence_lo=lo, fence_hi=hi, stale_hold_s=0.3).validate(1)
    SafetyConfig(fence_lo=lo, fence_hi=hi, stale_hold_s=0.1).validate(1)


def test_low_battery_lands(tmp_path, world):
    t_fault = []
    pol = Hook(2, 150, lambda: (t_fault.append(world.t), world.faults[1].update(vbat_bias=-1.0,
                                                                                 vbat_bias_after=world.t)))
    r, res = fly(tmp_path, world, policy=pol)
    assert ("battery", "land") in kinds(res, 1) and ("peer", "land") in kinds(res, 0)
    ev = [e for e in res.events if e["kind"] == "battery"][0]
    # 1 s moving mean: with a -1 V step the mean crosses 3.2 V after (v0 - 3.2) / 1 V of the window
    a, _ = load_flight(res.dir)
    v0 = a["log"][a["t"] < t_fault[0], 1, 12][-50:].mean()
    assert ev["t"] == pytest.approx(t_fault[0] + (v0 - r.safety.min_vbat), abs=0.06)
    for i in range(2):
        assert_down(world, i)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_action_switches_to_fallback(tmp_path, world, bad):
    pol = Wrap(2, 50, 0, lambda a: np.array([bad, 0.0, 0.0, 40000.0]))
    r, res = fly(tmp_path, world, policy=pol)
    assert kinds(res) == [("nan_action", "fallback")]
    assert res.final_phase == ["landed", "landed"]
    a, m = load_flight(res.dir)
    pol_rows = a["phase"][:, 0] == POLICY
    assert np.all(np.isfinite(a["cmd"][pol_rows, 0])) and np.abs(a["cmd"][:, :, :3][np.isfinite(a["cmd"][:, :, :3])]).max() < 100
    for i in range(2):
        assert_down(world, i)


def test_nonfinite_action_without_fallback_lands(tmp_path, world):
    pol = Wrap(2, 50, 1, lambda a: a * np.nan)
    r, res = fly(tmp_path, world, policy=pol, fallback=None)
    assert ("nan_action", "land") in kinds(res, 1) and ("peer", "land") in kinds(res, 0)
    for i in range(2):
        assert_down(world, i)


def test_max_flight_time_lands(tmp_path, world):
    lo, hi = RoomConfig().fence_for(world.takeoff_xy())
    cfg = SafetyConfig(fence_lo=lo, fence_hi=hi, max_flight_s=4.0)
    r, res = fly(tmp_path, world, safety=cfg, flight_time_s=20.0)
    ev = [e for e in res.events if e["kind"] == "max_time"]
    assert ev and 4.0 <= ev[0]["t"] - r.t_takeoff[0] <= 4.1
    assert res.final_phase == ["landed", "landed"]


def test_separation_lands_both(tmp_path, world):
    xy = world.takeoff_xy()
    d = xy[1] - xy[0]
    tg = TargetSchedule([(0, np.array([[0, 0, 0.5], [0, 0, 0.5]])),
                         (1.0, np.array([[0.85 * d[0], 0.85 * d[1], 0.5], [0, 0, 0.5]]))], 2)
    r, res = fly(tmp_path, world, targets=tg)
    assert ("separation", "land") in kinds(res, 0)
    assert ("peer", "land") in kinds(res, 1) and ("separation", "none (already landing)") in kinds(res, 1)
    assert res.final_phase == ["landed", "landed"]
    for i in range(2):
        assert_down(world, i)


def test_link_error_is_logged_and_flight_continues(tmp_path, world):
    calls = {"n": 0}
    orig = world.links[1].send_setpoint

    def flaky(*a):
        calls["n"] += 1
        if calls["n"] == 120:
            raise IOError("Too many packets lost")
        return orig(*a)

    world.links[1].send_setpoint = flaky
    r, res = fly(tmp_path, world)
    assert ("link_error", "none") in kinds(res, 1)
    assert res.final_phase == ["landed", "landed"]


def test_safety_config_cannot_be_loosened():
    lo, hi = RoomConfig().fence_for([[0, 0]])
    for k, v in (("max_tilt_deg", 90), ("stale_s", 1.0), ("min_vbat", 2.5), ("max_flight_s", 3600)):
        with pytest.raises(ValueError):
            SafetyConfig(fence_lo=lo, fence_hi=hi, **{k: v}).validate(1)
    with pytest.raises(ValueError):
        SafetyConfig().validate(1)                                  # no geofence
    with pytest.raises(ValueError):
        RoomConfig(x=(-1, 1), y=(-1, 1)).fence_for([[0, 0]])        # 1.5 m margin in a 2 m room


def test_tilt_formula():
    assert tilt_deg(0, 0) == 0
    assert tilt_deg(45, 0) == pytest.approx(45)
    assert tilt_deg(30, 40) == pytest.approx(np.degrees(np.arccos(np.cos(np.radians(30)) * np.cos(np.radians(40)))))


def test_manual_land_lands_gently_and_flight_stays_ok(tmp_path, world):
    """Key 'l' (KillSwitch.request_land): every airborne drone gets an HL land -- motors keep running, no e-stop."""
    from deploy.safety import TimedLand
    r, res = fly(tmp_path, world, kill_switch=TimedLand(4.0))
    assert kinds(res) == [("manual_land", "land"), ("manual_land", "land")]
    assert res.ok, res.events                                   # a manual landing is not a safety fault
    assert res.final_phase == ["landed", "landed"]
    for i in range(2):
        assert not world.fw[i].estopped
        assert not any(p[1] == 9 for p in world.packets[i]), "no emergency-stop packet for a manual landing"
        assert_down(world, i)
    ev = [e for e in res.events if e["kind"] == "manual_land"]
    assert all(e["reason"].startswith("timed land") and 4.0 <= e["t"] < 4.1 for e in ev)


def test_manual_land_during_takeoff(tmp_path, world):
    from deploy.safety import TimedLand
    r, res = fly(tmp_path, world, kill_switch=TimedLand(0.5))  # still in the HL takeoff
    assert kinds(res) == [("manual_land", "land"), ("manual_land", "land")]
    assert res.final_phase == ["landed", "landed"]
    for i in range(2):
        assert not world.fw[i].estopped
        assert_down(world, i)


def test_keyboard_l_lands_and_kill_keys_still_kill():
    import io
    import time
    from deploy.safety import KeyboardKillSwitch
    k = KeyboardKillSwitch(stream=io.StringIO("l"))
    for _ in range(100):
        if k.land_requested():
            break
        time.sleep(0.01)
    assert k.land_requested() == "keyboard land (l)" and k.poll(0.0) is None   # land, NOT a kill
    k.close()
    for ch, name in ((" ", "space"), ("q", "q"), ("\x1b", "esc"), ("\n", "enter")):
        k = KeyboardKillSwitch(stream=io.StringIO(ch))
        for _ in range(100):
            if k.poll(0.0):
                break
            time.sleep(0.01)
        assert k.poll(0.0) == f"keyboard kill ({name})" and k.land_requested() is None
        k.close()
    k = KeyboardKillSwitch(stream=io.StringIO("lq"))           # land first, then a kill still e-stops
    for _ in range(100):
        if k.poll(0.0):
            break
        time.sleep(0.01)
    assert k.land_requested() == "keyboard land (l)" and k.poll(0.0) == "keyboard kill (q)"
    k.close()
