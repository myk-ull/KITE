"""deploy/drones.py: per-drone expert thrust_base for real drones; MLP shadow experts stay at the training value."""
import numpy as np
import pytest

from deploy.drones import DEFAULT_THRUST_BASE, address, apply_thrust_base, drone_config, flying_experts, load
from runtime.expert import PositionExpert, TrackingExpert

D1 = "radio://0/80/2M/E7E7E7E701"


def test_address_parsing():
    assert address(D1) == "E7E7E7E701"
    assert address("radio://0/80/2M/e7e7e7e702?safelink=0") == "E7E7E7E702"
    assert address("radio://0/80/2M") is None and address("sim://0") is None and address(None) is None


def test_registry_has_drone_1_from_c4():
    reg = load()
    assert reg["E7E7E7E701"]["thrust_base"] == 38800
    cfg = drone_config([D1, "radio://0/80/2M/E7E7E7E702", "sim://1"])
    assert [c["thrust_base"] for c in cfg] == [38800.0, DEFAULT_THRUST_BASE, DEFAULT_THRUST_BASE]
    assert cfg[0]["name"] == "drone 1" and cfg[2]["address"] is None


def test_expert_policy_and_fallback_get_it_and_per_drone_values():
    pol, fb = PositionExpert(2), TrackingExpert(2)
    ex = flying_experts(pol, fb)
    assert ex == [pol, fb] or (ex[0] is pol and ex[1] is fb)
    tb = apply_thrust_base(ex, drone_config([D1, "radio://0/80/2M/E7E7E7E702"]))
    assert tb == [38800.0, 41000.0]
    assert np.allclose(pol.g["thrust_base"], [38800, 41000]) and pol.metadata["gains"]["thrust_base"] == tb
    # the per-drone value reaches the thrust command: same state, only thrust_base differs -> 2200 u16 apart
    log = np.zeros((2, 13)); log[:, 2] = 0.5
    a = pol.act(log, np.array([[0, 0, 0.5], [0, 0, 0.5]], float))
    assert abs((a[1, 3] - a[0, 3]) - 2200.0) < 1.0


def test_mlp_shadow_is_never_touched():
    from runtime.mlp import MLPPolicy
    for path in ("models/fly/student.npz", "models/track/student.npz"):
        pol = MLPPolicy.load(path, 1)
        fb = PositionExpert(1)
        ex = flying_experts(pol, fb)
        assert len(ex) == 1 and ex[0] is fb, path
        apply_thrust_base(ex, drone_config([D1]))
        assert fb.g["thrust_base"] == 38800.0
        assert pol.shadow.g["thrust_base"] == 41000.0, path          # what the MLP was trained with


def test_wrapped_and_calibration_experts():
    from calib.flights import FLIGHTS, CalibPolicy
    from ui.live import LivePolicy
    inner = PositionExpert(1)
    assert flying_experts(LivePolicy(inner, 1)) == [inner]
    cp = CalibPolicy(1, FLIGHTS["C4"]())
    assert flying_experts(cp) == [cp.expert]


def test_runner_applies_it_for_a_real_address_and_logs_it(tmp_path):
    pytest.importorskip("cflib")
    from deploy.runner import FlightRunner, load_flight
    from deploy.sim_link import SimWorld
    from deploy.targets import TargetSchedule
    w = SimWorld(1, seed=5, pacing="fast")
    w.links[0].uri = D1                                               # pretend this sim drone is drone 1
    pol = PositionExpert(1)
    r = FlightRunner(w.links, pol, TargetSchedule([(0, (0, 0, 0.5))], 1), clock=w.clock,
                     takeoff_xy=w.takeoff_xy(), out_dir=tmp_path, takeoff_duration=1.5, settle_s=0.5,
                     flight_time_s=3.0)
    assert pol.g["thrust_base"] == 38800.0 and r.fallback.g["thrust_base"] == 38800.0
    res = r.run()
    assert res.ok, res.events
    _, m = load_flight(res.dir)
    assert m["drone_config"][0]["thrust_base"] == 38800.0 and m["drone_config"][0]["address"] == "E7E7E7E701"


def test_sim_links_keep_the_default(tmp_path):
    pytest.importorskip("cflib")
    from deploy.runner import FlightRunner
    from deploy.sim_link import SimWorld
    from deploy.targets import TargetSchedule
    w = SimWorld(1, seed=5, pacing="fast")
    pol = PositionExpert(1)
    FlightRunner(w.links, pol, TargetSchedule([(0, (0, 0, 0.5))], 1), clock=w.clock, takeoff_xy=w.takeoff_xy(),
                 out_dir=tmp_path)
    assert pol.g["thrust_base"] == 41000.0
