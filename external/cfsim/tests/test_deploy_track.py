"""deploy/runner.py with moving targets (plan-track.md "Build contract" 6): (N, 6) target schedules, the fallback
chosen by the policy's task, the flight record's target_vel, and MLP #1's (N, 3) path unchanged."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from deploy.runner import FlightRunner, load_flight, policy_task_info, split_target, target_velocity_aware
from deploy.sim_link import SimWorld
from deploy.targets import preset
from runtime.expert import PositionExpert, TrackingExpert

pytest.importorskip("cflib")
ROOT = Path(__file__).resolve().parents[1]
STUDENT = ROOT / "models" / "fly" / "student.npz"
TRACK_STUDENT = ROOT / "models" / "track" / "student.npz"                    # MLP #2 (impl-track-ml), if trained
MLP1_SHA256 = "618f6dd30e7c89331edb3a24efd1d9aaa29e918170e3ab211304277581ec55bd"   # recorded before plan-track work


class Circle:
    """(N, 6) schedule: hover at (0, 0, h) for t0 s, then a horizontal circle (radius r, speed v) through it."""

    def __init__(self, n, h=0.6, r=0.4, v=0.4, t0=1.0):
        self.n, self.h, self.r, self.v, self.t0 = n, h, r, v, t0

    def at(self, t):
        if t < self.t0:
            return np.array([0.0, 0.0, self.h, 0.0, 0.0, 0.0])
        w = self.v / self.r
        a = w * (t - self.t0)
        return np.array([self.r * np.sin(a), self.r * (1 - np.cos(a)), self.h,
                         self.v * np.cos(a), self.v * np.sin(a), 0.0])

    def __call__(self, t, logs=None):
        return np.tile(self.at(t), (self.n, 1))

    def points(self, n):
        return np.stack([np.tile(self.at(t), (n, 1)) for t in np.arange(0, 12, 0.1)])


class FakeTrack:
    """Stand-in for MLP #2: metadata task "track", takes (N, 6), flies with a TrackingExpert, records its inputs."""

    def __init__(self, n):
        self.ex = TrackingExpert(n)
        self.metadata = {**self.ex.metadata, "task": "track", "obs_version": 3, "max_target_speed": 0.5}
        self.seen = []

    def reset(self, mask=None):
        self.ex.reset(mask)

    def act(self, log, target):
        self.seen.append(np.array(target, float))
        return self.ex.act(log, target)


def _run(tmp_path, world, policy, targets, **kw):
    kw.setdefault("flight_time_s", 6.0)
    r = FlightRunner(world.links, policy, targets, clock=world.clock, takeoff_xy=world.takeoff_xy(),
                     out_dir=tmp_path, takeoff_duration=1.5, settle_s=0.5, **kw)
    return r, r.run()


def _record(fn):
    seen = []

    def wrapped(log, target):
        seen.append(np.array(target, float))
        return fn(log, target)
    return wrapped, seen


def test_mlp1_model_file_unchanged():
    assert hashlib.sha256(STUDENT.read_bytes()).hexdigest() == MLP1_SHA256


def test_split_target_and_velocity_awareness():
    full, pos, vel = split_target(np.arange(12.0).reshape(2, 6), 2)
    # by SHAPE (audit mm6): one (6,) row for n = 2 is ambiguous (2 positions? 1 position + velocity?) -> refused
    for bad, n in ((np.arange(6.0), 2), (np.arange(12.0), 2), (np.zeros((1, 6)), 2), (np.zeros((2, 4)), 2),
                   (np.zeros((2, 3, 1)), 2), (np.zeros(4), 1)):
        with pytest.raises(ValueError):
            split_target(bad, n)
    assert split_target(np.arange(6.0), 1)[0].shape == (1, 6) and split_target([0, 0, 1.0], 1)[0].shape == (1, 3)
    assert full.shape == (2, 6) and np.array_equal(pos, [[0, 1, 2], [6, 7, 8]]) and np.array_equal(vel[1], [9, 10, 11])
    full, pos, vel = split_target([[1.0, 2, 3]], 1)
    assert full.shape == (1, 3) and np.array_equal(vel, np.zeros((1, 3)))
    assert target_velocity_aware(TrackingExpert(1)) and not target_velocity_aware(PositionExpert(1))
    assert target_velocity_aware(FakeTrack(1)) and not target_velocity_aware(None)
    from runtime.mlp import MLPPolicy
    assert not target_velocity_aware(MLPPolicy.load(STUDENT, 1))              # MLP #1: task fly_to, obs v2

    class Explicit:
        accepts_target_vel = False
        metadata = {"task": "track"}
    assert not target_velocity_aware(Explicit())


def test_track_policy_gets_n6_and_tracking_fallback(tmp_path):
    w = SimWorld(1, seed=11)
    pol = FakeTrack(1)
    sched = Circle(1)
    r, res = _run(tmp_path, w, pol, sched)
    assert type(r.fallback) is TrackingExpert                           # task "track" -> MLP #2's own teacher
    assert res.ok, res.events
    assert pol.seen and all(t.shape == (1, 6) for t in pol.seen)
    A, meta = load_flight(res.dir)
    assert meta["fallback"] == "TrackingExpert"
    tv, tg, ph, t = A["target_vel"], A["target"], A["phase"], A["t"]
    assert tv.shape == tg.shape == (len(t), 1, 3)
    pol_rows = np.all(np.isfinite(tg[:, 0]), axis=1)
    assert pol_rows.sum() > 400 and np.all(np.isnan(tv[~pol_rows]))
    speed = np.linalg.norm(tv[pol_rows, 0], axis=1)
    assert np.isclose(speed.max(), 0.4, atol=1e-9) and speed.min() == 0.0      # hover first, then the 0.4 m/s circle
    # positions in the record = the schedule's positions; the velocities = its velocities
    seen = np.array([s[0] for s in pol.seen])
    assert np.allclose(seen[:, :3], tg[pol_rows, 0][:len(seen)]) and np.allclose(seen[:, 3:], tv[pol_rows, 0][:len(seen)])
    # feed-forward keeps the estimate on the moving marker (2 s after the circle started)
    est = A["log"][pol_rows, 0, :3]
    tt = t[pol_rows] - t[pol_rows][0]
    late = tt > 3.5
    err = np.linalg.norm(est[late] - tg[pol_rows, 0][late], axis=1)
    print(f"\ntracking error on a 0.4 m/s circle (FakeTrack = TrackingExpert): mean {err.mean() * 100:.1f} cm")
    assert err.mean() < 0.10


def test_mlp1_path_unchanged_n3(tmp_path):
    """MLP #1 + (N, 3) preset: PositionExpert fallback, (N, 3) to policy and fallback, target_vel 0 / NaN."""
    from runtime.mlp import MLPPolicy
    w = SimWorld(1, seed=12)
    pol = MLPPolicy.load(STUDENT, 1)
    pol.act, seen = _record(pol.act)
    r = FlightRunner(w.links, pol, preset("step", 0.5, 1), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=tmp_path,
                     takeoff_duration=1.5, settle_s=0.5, flight_time_s=5.0)
    assert type(r.fallback) is PositionExpert
    r.fallback.act, fb_seen = _record(r.fallback.act)
    res = r.run()
    assert res.ok, res.events
    assert seen and all(s.shape == (1, 3) for s in seen) and all(s.shape == (1, 3) for s in fb_seen)
    A, meta = load_flight(res.dir)
    assert meta["fallback"] == "PositionExpert"
    rows = np.all(np.isfinite(A["target"][:, 0]), axis=1)
    assert np.all(A["target_vel"][rows] == 0.0) and np.all(np.isnan(A["target_vel"][~rows]))


def test_n6_schedule_gives_mlp1_positions_only(tmp_path):
    """A moving (N, 6) schedule with MLP #1: the policy and its PositionExpert fallback see positions only."""
    from runtime.mlp import MLPPolicy
    w = SimWorld(1, seed=13)
    pol = MLPPolicy.load(STUDENT, 1)
    pol.act, seen = _record(pol.act)
    r = FlightRunner(w.links, pol, Circle(1, v=0.3), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=tmp_path,
                     takeoff_duration=1.5, settle_s=0.5, flight_time_s=5.0)
    assert type(r.fallback) is PositionExpert
    r.fallback.act, fb_seen = _record(r.fallback.act)
    res = r.run()
    assert res.ok, res.events
    assert seen and all(s.shape == (1, 3) for s in seen + fb_seen)
    A, _ = load_flight(res.dir)
    rows = np.all(np.isfinite(A["target"][:, 0]), axis=1)
    assert np.isclose(np.linalg.norm(A["target_vel"][rows, 0], axis=1).max(), 0.3)


def test_static_checks_use_positions_of_n6_points(tmp_path):
    w = SimWorld(1, seed=0)

    class Far(Circle):
        def points(self, n):
            p = super().points(n)
            p[5, :, 0] = 50.0                                            # one far point (x), velocity columns fine
            return p
    ok = FlightRunner(w.links, FakeTrack(1), Circle(1), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=tmp_path)
    assert ok.static_checks() == []
    bad = FlightRunner(w.links, FakeTrack(1), Far(1), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=tmp_path)
    assert any("outside the geofence" in p for p in bad.static_checks())


@pytest.mark.skipif(not TRACK_STUDENT.exists(), reason="models/track/student.npz not trained yet")
def test_real_mlp2_gets_n6_and_tracking_fallback(tmp_path):
    """The real MLP #2 file: task "track" -> TrackingExpert fallback, (N, 6) to policy and fallback, follows a circle."""
    from runtime.mlp import MLPPolicy
    w = SimWorld(1, seed=14)
    pol = MLPPolicy.load(TRACK_STUDENT, 1)
    assert pol.task == "track" and pol.obs_version == 3 and target_velocity_aware(pol)
    pol.act, seen = _record(pol.act)
    r = FlightRunner(w.links, pol, Circle(1), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=tmp_path,
                     takeoff_duration=1.5, settle_s=0.5, flight_time_s=6.0)
    assert type(r.fallback) is TrackingExpert
    r.fallback.act, fb_seen = _record(r.fallback.act)
    res = r.run()
    assert res.ok, res.events
    assert seen and all(s.shape == (1, 6) for s in seen + fb_seen)
    A, meta = load_flight(res.dir)
    assert meta["fallback"] == "TrackingExpert"
    rows = np.all(np.isfinite(A["target"][:, 0]), axis=1)
    tt = A["t"][rows] - A["t"][rows][0]
    late = tt > 3.5
    err = np.linalg.norm(A["log"][rows, 0, :3][late] - A["target"][rows, 0][late], axis=1)
    print(f"\ntracking error on a 0.4 m/s circle (real MLP #2): mean {err.mean() * 100:.1f} cm")
    assert err.mean() < 0.10


def _mlp_with_metadata(path, **change):
    """An MLPPolicy from ``path`` with its metadata edited in memory (None value = key removed)."""
    import json
    from runtime.mlp import MLPPolicy
    with np.load(path, allow_pickle=False) as z:
        params = {k: z[k] for k in z.files}
    md = json.loads(str(params["metadata_json"]))
    for k, v in change.items():
        if v is None:
            md.pop(k, None)
        else:
            md[k] = v
    params["metadata_json"] = np.array(json.dumps(md))
    return MLPPolicy(params, 1)


@pytest.mark.skipif(not TRACK_STUDENT.exists(), reason="models/track/student.npz not trained yet")
def test_task_from_mlppolicy_rules_and_inconsistent_metadata_refused(tmp_path):
    """Audit mm3: task / velocity awareness / fallback by MLPPolicy's own rules (task, else by obs version), and
    inconsistent metadata refused before connecting (not overridable)."""
    w = SimWorld(1, seed=0)

    def runner(pol, **kw):
        return FlightRunner(w.links, pol, Circle(1), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=tmp_path, **kw)

    # v3 without "task": MLPPolicy says "track" -> (N, 6) + TrackingExpert, flies
    r = runner(_mlp_with_metadata(TRACK_STUDENT, task=None))
    assert r.task_info["task"] == "track" and r._policy_vel and type(r.fallback) is TrackingExpert
    assert r.static_checks() == []
    cases = {
        "v3 without max_target_speed": (TRACK_STUDENT, dict(max_target_speed=None), "without metadata max_target_speed"),
        "v3 labelled fly_to": (TRACK_STUDENT, dict(task="fly_to"), "obs_version 3"),
        "v2 labelled track": (STUDENT, dict(task="track"), "obs_version 2"),
    }
    for name, (path, change, msg) in cases.items():
        pol = _mlp_with_metadata(path, **change)
        info = policy_task_info(pol)
        assert info["problems"] and msg in " ".join(info["problems"]), (name, info)
        for allow in (False, True):
            probs = runner(pol, allow_metadata_mismatch=allow).static_checks()
            assert any("policy task / inputs" in p and msg in p for p in probs), (name, allow, probs)
    # the shipped files: consistent
    from runtime.mlp import MLPPolicy
    for path, task, aware in ((STUDENT, "fly_to", False), (TRACK_STUDENT, "track", True)):
        info = policy_task_info(MLPPolicy.load(path, 1))
        assert (info["task"], info["velocity_aware"], info["problems"]) == (task, aware, [])
    assert policy_task_info(MLPPolicy.load(TRACK_STUDENT, 1))["max_target_speed"] == 0.5


@pytest.mark.skipif(not TRACK_STUDENT.exists(), reason="models/track/student.npz not trained yet")
def test_real_mlp2_equals_teacher_on_the_same_seed(tmp_path):
    """Audit: the runner's MLP #2 vs TrackingExpert comparison on the SAME sim seed (the earlier 6.2 vs 4.2 cm were
    two different seeds)."""
    from runtime.mlp import MLPPolicy
    errs = {}
    for name in ("mlp2", "teacher"):
        w = SimWorld(1, seed=14)
        pol = MLPPolicy.load(TRACK_STUDENT, 1) if name == "mlp2" else FakeTrack(1)
        r = FlightRunner(w.links, pol, Circle(1), clock=w.clock, takeoff_xy=w.takeoff_xy(), out_dir=tmp_path / name,
                         takeoff_duration=1.5, settle_s=0.5, flight_time_s=6.0)
        res = r.run()
        assert res.ok, res.events
        A, _ = load_flight(res.dir)
        rows = np.all(np.isfinite(A["target"][:, 0]), axis=1)
        tt = A["t"][rows] - A["t"][rows][0]
        late = tt > 3.5
        errs[name] = float(np.linalg.norm(A["log"][rows, 0, :3][late] - A["target"][rows, 0][late], axis=1).mean())
    print(f"\nseed 14, 0.4 m/s circle: MLP #2 {errs['mlp2'] * 100:.2f} cm, TrackingExpert {errs['teacher'] * 100:.2f} cm")
    assert abs(errs["mlp2"] - errs["teacher"]) < 0.005
