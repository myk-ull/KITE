"""Mission control, moving marker (plan-track.md "UI behaviour" / D5): drag live (/api/stream), preset paths
(/api/path, /api/hold), path Preview, and the plan-ui.md security / safety rules on the new endpoints. Sim only."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from deploy.runner import load_flight
from ui.live import (PATH_SLANT, MAX_TARGET_ACCEL, MAX_TARGET_SPEED, MOVING_SEP_MARGIN, STREAM_SILENCE_S, LiveTarget, Predictor,
                     build_path, check_moving_separation, check_path, path_params_problems, target_box)

BRAKE_S = MAX_TARGET_SPEED / MAX_TARGET_ACCEL                  # 0.33 s: 0.5 m/s -> 0 at 1.5 m/s^2

from test_ui import Client, Poller, _ready, _serve, _takeoff_to_policy, _wait, raw

pytest.importorskip("cflib")


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def now(self):
        return self.t


# ------------------------------------------------------------------------------------------------ units: drag live
def _drag(lt, clk, i, pts, hz=20.0, end=False):
    out = []
    for k, p in enumerate(pts):
        out.append(lt.stream(i, p, end=end and k == len(pts) - 1))
        clk.t += 1.0 / hz
    return out


def test_stream_follows_a_steady_drag_and_caps_speed():
    clk = FakeClock()
    lt = LiveTarget(1, [0, 0, 1.0], clk, with_velocity=True)
    assert lt(0.0).shape == (1, 6) and LiveTarget(1, [0, 0, 1.0], clk)(0.0).shape == (1, 3)
    u = 0.3                                                      # drag at 0.3 m/s for 2 s, 20 Hz messages
    pts = [[u * k / 20.0, 0.0, 1.0] for k in range(40)]
    _drag(lt, clk, 0, pts)
    f = lt.full()[0]
    assert abs(f[3] - u) < 0.01 and abs(f[4]) < 1e-9             # velocity = the drag speed
    lag = pts[-1][0] - f[0]
    assert 0.0 < lag < 0.2 * u + 1e-9                            # lags the dragged point by < u * 0.2 s
    # a fast drag (1.5 m/s): the marker never exceeds 0.5 m/s, and keeps moving toward the dragged point
    speeds = []
    for k in range(40):
        lt.stream(0, [f[0] + 1.5 * k / 20.0, 0.0, 1.0])
        for _ in range(5):                                       # what the 100 Hz control loop sees
            speeds.append(np.linalg.norm(lt.full()[0, 3:]))
            clk.t += 0.01
    assert max(speeds) <= MAX_TARGET_SPEED + 1e-12 and np.isclose(max(speeds), MAX_TARGET_SPEED)
    assert lt.stream(0, [f[0] + 3.0, 0, 1.0])["capped"]


def test_stream_release_and_silence_hold():
    clk = FakeClock()
    lt = LiveTarget(1, [0, 0, 1.0], clk, with_velocity=True)
    pts = [[0.3 * k / 20.0, 0.0, 1.0] for k in range(30)]
    _drag(lt, clk, 0, pts, end=True)                             # released at pts[-1]
    clk.t += 0.5 - 0.05
    f = lt.full()[0]
    assert np.allclose(f[:3], pts[-1]) and np.all(f[3:] == 0)    # at the release point, still, within 0.5 s
    # fast drag far ahead, then the stream just stops (no release): the marker holds within 0.5 s
    for k in range(10):
        lt.stream(0, [0.5 + 0.2 * k, 0.0, 1.0])
        clk.t += 0.05
    clk.t += STREAM_SILENCE_S + BRAKE_S + 0.02                  # steers for 0.5 s, then brakes (<= 0.33 s)
    a = lt.full()[0]
    clk.t += 2.0
    b = lt.full()[0]
    assert np.all(a[3:] == 0) and np.allclose(a, b) and a[0] < 0.5 + 0.2 * 9   # stopped short, holding
    # hold(): the marker brakes to a stop (no velocity step) and rests where hold() said
    lt.stream(0, [3.0, 0, 1.0])
    clk.t += 0.6
    here = lt.full()[0, :3].copy()
    p = lt.hold(0)
    assert 0.0 < np.linalg.norm(p - here) <= MAX_TARGET_SPEED ** 2 / (2 * MAX_TARGET_ACCEL) + 1e-3
    clk.t += 1.0
    assert np.allclose(lt.full()[0, :3], p) and lt.modes() == ["hold"]


def _ticks(lt, clk, seconds, out):
    for _ in range(int(round(seconds / 0.01))):
        out.append(lt.full()[0].copy())
        clk.t += 0.01


def test_marker_velocity_ramps_never_steps():
    """Audit mm7: drag start (a 1.2 m flick from rest), release arrival, silence, hold: the marker velocity changes
    by <= MAX_TARGET_ACCEL * dt per 100 Hz tick and never exceeds the speed cap; it rests exactly at the release."""
    clk = FakeClock()
    lt = LiveTarget(1, [0, 0, 1.0], clk, with_velocity=True)
    F = []
    for k in range(10):                                          # flick: 1.2 m in 0.5 s, then released
        lt.stream(0, [0.12 * (k + 1), 0.0, 1.0], end=k == 9)
        _ticks(lt, clk, 0.05, F)
    _ticks(lt, clk, 3.0, F)
    F = np.array(F)
    dv = np.linalg.norm(np.diff(F[:, 3:], axis=0), axis=1)
    assert dv.max() <= MAX_TARGET_ACCEL * 0.01 + 1e-9 and np.linalg.norm(F[:, 3:], axis=1).max() <= 0.5 + 1e-12
    assert np.isclose(np.linalg.norm(F[:, 3:], axis=1).max(), 0.5)
    assert np.allclose(F[-1, :3], [1.2, 0, 1.0]) and np.all(F[-1, 3:] == 0) and F[:, 0].max() <= 1.2 + 1e-4
    # silence after a fast drag, and a hold while moving: braking at <= MAX_TARGET_ACCEL, stops within 0.34 s
    for stop in ("silence", "hold"):
        G = []
        lt.stream(0, [3.0, 0.0, 1.0])
        _ticks(lt, clk, 0.45, G)                                 # up to speed (0.33 s)
        if stop == "hold":
            lt.hold(0)
        _ticks(lt, clk, 1.0, G)
        G = np.array(G)
        sp = np.linalg.norm(G[:, 3:], axis=1)
        assert np.linalg.norm(np.diff(G[:, 3:], axis=0), axis=1).max() <= MAX_TARGET_ACCEL * 0.01 + 1e-9, stop
        k0 = 45 if stop == "hold" else 50                       # braking starts here
        assert sp[k0 - 1] > 0.45 and np.all(sp[k0 + 35:] == 0), (stop, sp[k0 - 2:k0 + 40])
        lt.set(0, [0, 0, 1.0])


# ------------------------------------------------------------------------------------------------ units: paths
@pytest.mark.parametrize("kind", ["line", "circle", "figure8", "figure8_slant"])
def test_build_path_speed_lead_in_and_ends(kind):
    start = np.array([0.0, 0.0, 0.4])
    size = 1.6 if kind.startswith("figure8") else 1.0                   # figure-8: its tips need size >= 9.6 v^2 / 1.5
    p = build_path(kind, [0.5, 0.2, 1.0], size, 0.4, 2, start=start)
    P, V, dt = p["P"], p["V"], p["dt"]
    assert np.allclose(P[0], start) and np.all(V[0] == 0) and np.linalg.norm(V[-1]) < 1e-9
    assert p["lead_in_s"] >= 2.0 and p["max_speed"] <= MAX_TARGET_SPEED + 1e-9
    assert np.abs(np.gradient(P, dt, axis=0) - V)[1:-1].max() < 0.02          # velocities = the path's derivative
    body = P[int(round(p["lead_in_s"] / dt)):]
    if kind == "circle":
        assert np.allclose(np.linalg.norm(body[:, :2] - [0.5, 0.2], axis=1), 0.5, atol=1e-3)
    elif kind == "line":
        assert np.allclose(body[:, 1:], [0.2, 1.0]) and np.isclose(body[:, 0].min(), 0.0) and np.isclose(body[:, 0].max(), 1.0)
    else:
        assert np.isclose(np.ptp(body[:, 0]), 1.6, atol=1e-3) and np.isclose(np.ptp(body[:, 1]), 0.8, atol=1e-3)
        dz = body[:, 2] - 1.0                                   # figure8: flat; slanted: z - 1 = 0.5 (x - 0.5)
        assert np.allclose(dz, PATH_SLANT * (body[:, 0] - 0.5) if kind == "figure8_slant" else 0.0, atol=1e-3)
    assert np.linalg.norm(np.diff(V, axis=0), axis=1).max() / dt <= MAX_TARGET_ACCEL * 1.02     # within the envelope
    for bad in (dict(speed=0.6), dict(kind="spiral"), dict(repeats=0), dict(size=10.0), dict(axis="w"),
                dict(repeats=True)):
        kw = dict(kind=kind, center=[0.5, 0.2, 1.0], size=size, speed=0.4, repeats=1, axis="x") | bad
        with pytest.raises(ValueError):
            build_path(**kw)


def test_check_path_and_moving_separation():
    lo, hi = target_box(np.array([[-1.5, -1.5, -1.0]]), np.array([[1.5, 1.5, 2.5]]))
    ok = build_path("circle", [0.0, 0.0, 1.0], 1.6, 0.4, 1, start=[0, 0, 1.0])
    assert check_path(ok, 0, lo, hi) == []
    out = build_path("circle", [0.6, 0.0, 1.0], 1.6, 0.4, 1, start=[0, 0, 1.0])     # reaches x = 1.4 > 1.2
    probs = check_path(out, 0, lo, hi)
    assert len(probs) == 1 and "leaves the allowed volume: x reaches 1.40" in probs[0]
    hi_z = build_path("line", [0.0, 0.0, 1.5], 1.4, 0.3, 1, axis="z", start=[0, 0, 1.0])
    assert any("z reaches 2.20" in q for q in check_path(hi_z, 0, lo, hi))
    # separation: drone 1 hovers 0.6 m from the circle's edge (room frame)
    E = np.array([[0.0, 0.0, 1.0], [1.4, 0.0, 1.0]])
    T = np.array([[0.0, 0.0, 1.0], [1.4, 0.0, 1.0]])
    G = ok["P"][::10]
    p = check_moving_separation(0, G, E, T, [None, None])
    assert any("drone 1's current position" in q for q in p)
    E2 = E.copy()
    E2[1] = T[1] = [2.0, 0.0, 1.0]
    assert check_moving_separation(0, G, E2, T, [None, None]) == []
    # a point target of drone 1 against drone 0's active path
    p = check_moving_separation(1, np.array([[0.7, 0.3, 1.0]]), E2, T, [G, None], approach=(E2[1], [0.7, 0.3, 1.0]))
    assert any("where drone 0's marker is still going" in q for q in p)
    # moving-marker distances: min_separation + MOVING_SEP_MARGIN (a point 0.85 m from a moving path: refused)
    ring = np.array([[np.cos(a), np.sin(a), 1.0] for a in np.linspace(0, 2 * np.pi, 60)]) * [0.5, 0.5, 1]
    far = np.array([[0.5 + 0.85, 0.0, 1.0]])
    E3 = np.array([[0.0, 0.0, 1.0], [5.0, 5.0, 1.0]])
    assert any("< 1.0 m" in q for q in check_moving_separation(1, far, E3, None, [ring, None]))
    assert check_moving_separation(1, far + [0.2, 0, 0], E3, None, [ring, None]) == []
    # from_current: a drag that starts too close (the other drone came nearer) may move away, not closer
    away = np.array([[0.8, 0.0, 1.0], [1.0, 0.0, 1.0], [1.3, 0.0, 1.0]])
    E4 = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    assert check_moving_separation(0, away, E4, None, [None, None], from_current=True) == []
    assert check_moving_separation(0, away[::-1], E4, None, [None, None], from_current=True)


def test_path_params_checked_before_building():
    """Audit mm1 / mm5: acceleration (with the safe speed / size), ranges and duration from the parameters alone."""
    p = path_params_problems("circle", 0.3, 0.5, 1)
    assert len(p) == 1 and "1.67 m/s^2" in p[0] and "speed <= 0.47 m/s" in p[0] and "size >= 0.34 m" in p[0]
    assert path_params_problems("circle", 0.34, 0.5, 1) == [] and path_params_problems("line", 0.34, 0.5, 1) == []
    p = path_params_problems("figure8", 1.0, 0.4, 1)
    assert p and "speed <= 0.39 m/s" in p[0]
    assert any("takes 4879 s" in q for q in path_params_problems("figure8", 4.0, 0.05, 20))
    assert path_params_problems("circle", 1.0, 0.4, 10 ** 30) and path_params_problems("circle", float("nan"), 0.4, 1)
    assert path_params_problems("circle", 10 ** 400, 0.4, 1) and path_params_problems("circle", 1.0, True, 1)
    for kind, size, speed in (("line", 0.4, 0.5), ("circle", 0.4, 0.5), ("figure8", 1.6, 0.5), ("figure8_slant", 1.6, 0.5)):
        b = build_path(kind, [0, 0, 1], size, speed, 1, start=[0.4, 0.3, 0.8])
        acc = np.linalg.norm(np.diff(b["V"], axis=0), axis=1).max() / b["dt"]
        assert acc <= MAX_TARGET_ACCEL * 1.02 and check_path(b, 0, [-9, -9, 0], [9, 9, 9]) == [], (kind, acc)


def test_predictor_moving_marker_mlp1_lags_tracker_follows():
    path = build_path("circle", [0.5, 0.0, 1.0], 1.2, 0.5, 1, start=[0.0, 0.0, 0.4])
    traj = np.hstack([path["P"], path["V"]])
    res = {}
    track_student = Path(__file__).resolve().parents[1] / "models" / "track" / "student.npz"
    specs = ("expert", "expert-track") + ((str(track_student),) if track_student.exists() else ())
    for spec in specs:
        r = Predictor(spec, takeoff_height=0.4).predict(None, traj, seconds=path["duration_s"] + 2,
                                                        score_from_s=path["lead_in_s"])
        assert len(r["target_path"]) == len(r["path"]) and not r["verdict"]["crashed"]
        assert r["velocity_aware"] == (spec != "expert")
        res[spec] = r["verdict"]["track_err_est_mean"]
    print(f"\npredicted mean tracking error, 0.5 m/s circle: expert {res['expert'] * 100:.1f} cm, "
          f"expert-track {res['expert-track'] * 100:.1f} cm")
    assert res["expert-track"] < 0.10 < res["expert"] and res["expert-track"] < 0.5 * res["expert"]
    if len(specs) == 3:                                                   # the real MLP #2 (models/track/student.npz)
        print(f"predicted mean tracking error, real MLP #2: {res[specs[2]] * 100:.1f} cm")
        assert res[specs[2]] < 0.10 and res[specs[2]] < 0.5 * res["expert"]


# ------------------------------------------------------------------------------------------------ live server (sim)
@pytest.fixture(scope="module")
def tsrv(tmp_path_factory):
    mc, cl, httpd = _serve(["--sim", "--n", "1", "--seed", "4", "--policy", "expert-track"], tmp_path_factory)
    yield mc, cl, httpd
    httpd.shutdown()
    httpd.server_close()
    mc.close()


CIRCLE = {"kind": "circle", "size": 1.0, "speed": 0.4, "repeats": 1}


def test_config_reports_policy_task_and_speed_cap(tsrv):
    mc, cl, _ = tsrv
    c = cl.call("/api/config")[1]
    assert c["policy"] == "expert-track" and c["policy_task"] == "track" and c["policy_velocity_aware"] is True
    assert c["max_target_speed"] == 0.5 and c["path_kinds"] == ["line", "circle", "figure8", "figure8_slant"]
    assert c["path_lead_in_s"] == 2.0 and c["stream_silence_s"] == 0.5
    assert c["max_target_accel"] == 1.5 and c["moving_separation_margin"] == 0.3 and c["moving_modes_blocked"] is None
    assert c["max_target_speed_source"] == "UI cap" and c["flight_warn_s"] == 60


def test_new_endpoints_keep_the_security_rules(tsrv):
    """Token / Host / Origin / Content-Type / client id / controller apply to /api/stream, /api/path, /api/hold."""
    mc, cl, httpd = tsrv
    port = httpd.server_address[1]
    _ready(mc, cl)
    host = f"127.0.0.1:{port}"
    good = {"Host": host, "X-CF-Token": mc.token, "X-CF-Client": "winA", "Content-Type": "application/json"}
    body = {"/api/stream": b'{"drone": 0, "xyz": [0.5, 0, 1]}', "/api/hold": b'{"drone": 0}',
            "/api/path": b'{"drone": 0, "kind": "circle", "center": [0.5, 0, 1], "size": 1, "speed": 0.3}'}
    for path, b in body.items():
        for h, code in (({"X-CF-Token": "nope"}, 403), ({"X-CF-Token": ""}, 403),
                        ({"Content-Type": "text/plain"}, 415), ({"Origin": "http://evil.example"}, 403),
                        ({"Origin": "null"}, 403), ({"Host": "evil.example:80"}, 403)):
            st, hdr, _ = raw(port, "POST", path, {**good, **h}, b)
            assert st == code, (path, h, st)
            assert not any(k.lower().startswith("access-control") for k in hdr)
        st, _, out = raw(port, "POST", path, {k: v for k, v in good.items() if k != "X-CF-Client"}, b)
        assert st == 400 and b"X-CF-Client" in out
        st, _, out = raw(port, "POST", path, good, b)
        assert st == 400 and b"not flying" in out
    assert raw(port, "OPTIONS", "/api/stream", {"Host": host, "Origin": "http://evil.example"})[0] == 403
    assert not mc._flying
    # strict parsing
    for b in ({"drone": 0, "kind": "spiral", "center": [0, 0, 1], "size": 1, "speed": 0.3},
              {"drone": 0, "kind": "circle", "center": [0, 0], "size": 1, "speed": 0.3},
              {"drone": 0, "kind": "circle", "center": [0, 0, 1], "size": "1", "speed": 0.3},
              {"drone": 0, "kind": "circle", "center": [0, 0, 1], "size": 1, "speed": 0.3, "repeats": True},
              {"drone": 0, "kind": "circle", "center": [0, 0, 1], "size": 1, "speed": 0.3, "axis": 1},
              {"drone": True, "kind": "circle", "center": [0, 0, 1], "size": 1, "speed": 0.3}):
        st, r = cl.call("/api/path", b)
        assert st == 400 and r["problems"], b
    for b in ({"drone": 0, "xyz": [0, 0, True]}, {"drone": 0, "xyz": [0, 0, 1], "end": 1}, {"drone": 0}):
        assert cl.call("/api/stream", b)[0] == 400, b
    st, r = cl.call("/api/predict", {"drone": 0, "path": {**CIRCLE, "center": [0.5, 0, 1], "speed": 0.7}})
    assert st == 400 and "speed" in r["problems"][0]
    # audit mm4: huge integers / NaN / Infinity anywhere -> 400 (never 500 / 503)
    big = 10 ** 400
    for path, b in (("/api/stream", {"drone": 0, "xyz": [big, 0, 1]}), ("/api/target", {"drone": 0, "xyz": [0, big, 1]}),
                    ("/api/predict", {"drone": 0, "xyz": [0, 0, big]}),
                    ("/api/predict", {"drone": 0, "xyz": [0, 0, 1], "seconds": float("nan")}),
                    ("/api/predict", {"drone": 0, "xyz": [0, 0, 1], "seconds": float("inf")}),
                    ("/api/predict", {"drone": 0, "xyz": [0, 0, 1], "seconds": big}),
                    ("/api/predict", {"drone": 0, "path": {**CIRCLE, "center": [0, 0, big]}}),
                    ("/api/predict", {"drone": 0, "path": {**CIRCLE, "center": [0, 0, 1], "size": big}}),
                    ("/api/predict", {"drone": 0, "path": {**CIRCLE, "center": [0, 0, 1], "repeats": big}}),
                    ("/api/path", {"drone": 0, **CIRCLE, "center": [0, 0, 1], "speed": float("nan")}),
                    ("/api/path", {"drone": 0, **CIRCLE, "center": [float("-inf"), 0, 1]}),
                    ("/api/path", {"drone": big, **CIRCLE, "center": [0, 0, 1]}),
                    ("/api/land", {"drones": [big]})):
        st, r = cl.call(path, b)
        assert st in (400, 409) and r and r.get("problems"), (path, b, st, r)
    # audit mm5: an oversized path is refused from its parameters, without being built
    import ui.server as srv
    real = srv.build_path
    srv.build_path = lambda *a, **k: (_ for _ in ()).throw(AssertionError("built"))
    try:
        t0 = time.perf_counter()
        st, r = cl.call("/api/predict", {"drone": 0, "path": {"kind": "figure8", "center": [0, 0, 1], "size": 4.0,
                                                              "speed": 0.05, "repeats": 20}})
        assert st == 400 and any("takes 4879 s" in q for q in r["problems"]) and time.perf_counter() - t0 < 0.5, r
        st, r = cl.call("/api/predict", {"drone": 0, "path": {**CIRCLE, "center": [0, 0, 1], "size": 0.3, "speed": 0.5}})
        assert st == 400 and "too tight" in r["problems"][0] and "speed <= 0.47 m/s" in r["problems"][0], r
    finally:
        srv.build_path = real
    # controller only (while flying)
    poll = Poller(cl, 20.0)
    try:
        s = _takeoff_to_policy(mc, cl, poll)
        est = s["drones"][0]["est"]
        for path, b in (("/api/stream", {"drone": 0, "xyz": est}), ("/api/hold", {"drone": 0}),
                        ("/api/path", {"drone": 0, **CIRCLE, "center": est})):
            st, r = cl.call(path, b, cid="winB")
            assert st == 409 and "another window" in r["problems"][0] and r["controller"] == "winA", (path, r)
        assert mc._target.modes() == ["point"]
        assert cl.call("/api/land", {"drones": None})[0] == 200
        assert mc.wait_idle(20)
    finally:
        poll.stop()


def test_drag_live_and_preset_path_flight(tsrv, monkeypatch):
    """Drag live at 20 Hz (speed cap, clamping, release, hold on silence) and a preset circle (rejected when it leaves
    the fence; Stop path) on the tracking expert, with the page polling at 20 Hz: loop overruns 0, p99 < 2 ms."""
    mc, cl, _ = tsrv
    _ready(mc, cl)
    tlo, thi = (np.asarray(a)[0] for a in target_box(mc.fence_lo, mc.fence_hi))
    import ui.server as srv
    real_build, lock_held = srv.build_path, []

    def build_spy(*a, **k):                                      # audit mm5: never built under the target lock
        lock_held.append(mc._target_lock.locked())
        return real_build(*a, **k)
    monkeypatch.setattr(srv, "build_path", build_spy)
    poll = Poller(cl, 20.0)
    marker_speeds = []
    try:
        s = _takeoff_to_policy(mc, cl, poll)
        p0 = np.array(s["drones"][0]["target"])
        # --- drag live: 0.3 m/s along +x for 2 s, 20 Hz, then release
        t_start = time.perf_counter()
        for k in range(41):
            p = p0 + [0.3 * k / 20.0, 0.0, 0.0]
            st, r = cl.call("/api/stream", {"drone": 0, "xyz": p.tolist(), "end": k == 40})
            assert st == 200 and r["ok"] and not r["clamped"] and not r["capped"], r
            if k > 10:
                marker_speeds.append(poll.last["drones"][0]["marker_speed"])
            time.sleep(max(0.0, t_start + (k + 1) / 20.0 - time.perf_counter()))
        ms = np.array([m for m in marker_speeds if m is not None])
        assert abs(np.median(ms) - 0.3) < 0.03, ms
        time.sleep(0.7)                                          # comes to rest at the release point (<= 0.5 s)
        d = cl.state()["drones"][0]
        assert d["mode"] == "stream" and d["marker_speed"] == 0 and np.allclose(d["target"], p, atol=1e-3)
        assert d["err_true"] is not None and d["err_est_avg"] is not None
        assert _wait(lambda: np.linalg.norm(np.array(cl.state()["drones"][0]["est"]) - p) < 0.1, 3.0)
        # --- a point far outside the fence: clamped into the allowed box, marker capped at 0.5 m/s
        far = [float(thi[0] + 2.0), float(p[1]), 1.0]
        st, r = cl.call("/api/stream", {"drone": 0, "xyz": far})
        assert st == 200 and r["clamped"] and r["capped"] and np.isclose(r["goal"][0], thi[0], atol=1e-3)
        assert np.linalg.norm(r["target_vel"]) < 0.02                     # starts from rest: no velocity step
        time.sleep(0.4)
        assert 0.45 < cl.state()["drones"][0]["marker_speed"] <= 0.5     # ramped up at 1.5 m/s^2 (0.33 s)
        # --- no more messages: steers 0.5 s, then brakes to a stop (<= 0.33 s), short of the goal
        time.sleep(STREAM_SILENCE_S - 0.4 + BRAKE_S + 0.15)
        a = cl.state()["drones"][0]
        time.sleep(0.5)
        b = cl.state()["drones"][0]
        assert a["marker_speed"] == 0 and a["target"] == b["target"] and a["target"][0] < thi[0] - 0.05
        # --- preset path leaving the fence: rejected, nothing changes
        before = mc._target.get().copy()
        st, r = cl.call("/api/path", {"drone": 0, **CIRCLE, "center": [float(thi[0] - 0.2), 0.0, 1.0]})
        assert st == 400 and any("leaves the allowed volume" in q for q in r["problems"]), r
        assert np.allclose(mc._target.get(), before) and mc._target.modes() == ["stream"]
        # --- too tight for the trained envelope: refused with the safe speed
        st, r = cl.call("/api/path", {"drone": 0, **CIRCLE, "size": 0.3, "speed": 0.5, "center": before[0].tolist()})
        assert st == 400 and "too tight" in r["problems"][0] and "0.47 m/s" in r["problems"][0], r
        # --- circle around the centre of the allowed box, started while the marker still moves (it brakes first)
        c = [float((tlo[0] + thi[0]) / 2), float((tlo[1] + thi[1]) / 2), 1.0]
        st, pv = cl.call("/api/predict", {"drone": 0, "path": {**CIRCLE, "center": c}})
        assert st == 200 and pv["ok"] and pv["target_path"] and pv["verdict"]["track_err_est_mean"] < 0.1, pv["problems"]
        st, r = cl.call("/api/stream", {"drone": 0, "xyz": [float(tlo[0]), float(p[1]), 1.0]})
        assert st == 200
        time.sleep(0.3)
        assert cl.state()["drones"][0]["marker_speed"] > 0.3
        st, r = cl.call("/api/path", {"drone": 0, **CIRCLE, "center": c})
        assert st == 200 and r["ok"] and r["lead_in_s"] >= 2.0 and r["max_speed"] <= 0.5, r
        assert np.allclose(r["target_path"][0], mc._target.get()[0], atol=0.03)           # starts at the marker
        t_end = time.monotonic() + r["duration_s"] + 0.3
        mid = _wait(lambda: (lambda d: d if d["track"] and d["track"]["t"] > r["lead_in_s"] + 2 else None)(
            poll.last["drones"][0]), 15.0)
        assert mid["mode"] == "path" and 0.3 < mid["marker_speed"] <= 0.5
        time.sleep(max(0.0, t_end - time.monotonic()))
        tr = _wait(lambda: (lambda d: d["track"] if d["track"]["done"] else None)(cl.state()["drones"][0]), 2.0)
        assert tr["end"] == "path finished" and tr["mean_err_est"] < 0.10 and tr["samples"] > 50, tr
        print(f"\ncircle 0.4 m/s with expert-track: mean tracking error est {tr['mean_err_est'] * 100:.1f} cm, "
              f"true {tr['mean_err_true'] * 100:.1f} cm (preview said {pv['verdict']['track_err_est_mean'] * 100:.1f})")
        # --- a second path, stopped half way: the marker holds where it is
        st, r = cl.call("/api/path", {"drone": 0, **CIRCLE, "center": c})
        assert st == 200
        time.sleep(r["lead_in_s"] + 1.0)
        st, h = cl.call("/api/hold", {"drone": 0})
        assert st == 200
        time.sleep(BRAKE_S + 0.15)
        d = cl.state()["drones"][0]
        assert d["mode"] == "hold" and d["marker_speed"] == 0 and np.allclose(d["target"], h["target"])
        assert d["track"]["done"] and d["track"]["end"].startswith("stopped")
        assert cl.call("/api/land", {"drones": None})[0] == 200
        assert mc.wait_idle(20)
    finally:
        poll.stop()
    res = cl.state()["last_result"]
    assert res["ok"], res
    A, meta = load_flight(res["dir"])
    rows = np.all(np.isfinite(A["target"][:, 0]), axis=1)
    tg, tv = A["target"][rows, 0], A["target_vel"][rows, 0]
    assert np.linalg.norm(tv, axis=1).max() <= 0.5 + 1e-9
    assert np.all(tg >= tlo - 1e-9) and np.all(tg <= thi + 1e-9)                     # never left the allowed box
    assert np.abs(np.diff(tg, axis=0)).max() < 0.5 * 0.011                            # no jumps: <= 0.5 m/s * dt
    tt = A["t"][rows]
    acc = np.linalg.norm(np.diff(tv, axis=0), axis=1) / np.maximum(np.diff(tt), 1e-3)
    print(f"\nflight record: marker acceleration max {acc.max():.2f} m/s^2")
    assert acc.max() <= MAX_TARGET_ACCEL * 1.05                                      # no velocity steps (mm7)
    assert lock_held and not any(lock_held), lock_held
    kinds = [e[3] for e in meta["ui"]["targets"]["set"] if len(e) > 3]
    assert kinds.count("path") == 2 and "stream_end" in kinds and "hold" in kinds
    st_ = meta["stats"]
    print(f"loop with 20 Hz polling + 20 Hz drag stream: lateness p99 {st_['lateness_s']['p99'] * 1e3:.3f} ms, max "
          f"{st_['lateness_s']['p100'] * 1e3:.3f} ms, overruns {st_['overruns']}")
    assert st_["overruns"] == 0 and st_["lateness_s"]["p99"] < 0.002


def test_mlp1_lags_where_the_tracker_follows(tmp_path_factory):
    """The same preset circle with MLP #1 (positions only): it flies, and lags the marker more than the tracker."""
    mc, cl, httpd = _serve(["--sim", "--n", "1", "--seed", "4", "--policy", "models/fly/student.npz"], tmp_path_factory)
    try:
        c = cl.call("/api/config")[1]
        assert c["policy_task"] == "fly_to" and c["policy_velocity_aware"] is False and c["policy_obs_version"] == 2
        assert c["moving_modes_blocked"] is None                                    # n = 1: allowed, to compare
        tlo, thi = (np.asarray(a)[0] for a in target_box(mc.fence_lo, mc.fence_hi))
        ctr = [float((tlo[0] + thi[0]) / 2), float((tlo[1] + thi[1]) / 2), 1.0]
        poll = Poller(cl, 20.0)
        try:
            _takeoff_to_policy(mc, cl, poll)
            st, r = cl.call("/api/path", {"drone": 0, **CIRCLE, "center": ctr})
            assert st == 200, r
            tr = _wait(lambda: (lambda d: d["track"] if d["track"] and d["track"]["done"] else None)(
                poll.last["drones"][0]), r["duration_s"] + 3.0)
            assert tr and tr["end"] == "path finished", tr
            print(f"\ncircle 0.4 m/s with MLP #1: mean tracking error est {tr['mean_err_est'] * 100:.1f} cm")
            assert tr["mean_err_est"] > 0.10                     # ~ 0.4 / 2.0 = 20 cm steady lag (plan-track.md)
            assert cl.call("/api/land", {"drones": None})[0] == 200
            assert mc.wait_idle(20)
        finally:
            poll.stop()
        assert cl.state()["last_result"]["ok"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        mc.close()


# ------------------------------------------------------------------------------------------------ two drones
@pytest.fixture(scope="module")
def tsrv2(tmp_path_factory):
    mc, cl, httpd = _serve(["--sim", "--n", "2", "--seed", "0", "--policy", "expert-track"], tmp_path_factory)
    yield mc, cl, httpd
    httpd.shutdown()
    httpd.server_close()
    mc.close()


def test_two_drones_moving_marker_separation(tsrv2):
    mc, cl, _ = tsrv2
    txy = np.array(cl.call("/api/config")[1]["takeoff_xy_room"])

    def to(i, room_xy, z=1.0):
        return [float(room_xy[0] - txy[i, 0]), float(room_xy[1] - txy[i, 1]), z]

    _ready(mc, cl)
    poll = Poller(cl, 20.0)
    try:
        _takeoff_to_policy(mc, cl, poll)
        # path preview of drone 0 right over drone 1's position: refused (ok false), path still drawn
        st, pv = cl.call("/api/predict", {"drone": 0, "path": {**CIRCLE, "size": 1.2, "center": to(0, txy[1])}})
        assert st == 200 and not pv["ok"] and any("drone 1" in q for q in pv["problems"]) and pv["path"]
        st, r = cl.call("/api/path", {"drone": 0, **CIRCLE, "size": 1.2, "center": to(0, txy[1])})
        assert st == 400 and any("drone 1" in q for q in r["problems"]), r
        assert mc._target.modes() == ["point", "point"]
        # drone 0 circles on its own side; drone 1 may not Go or drag into that path
        c0 = (txy[0, 0] + 0.3, txy[0, 1] - 0.1)
        st, r = cl.call("/api/path", {"drone": 0, **CIRCLE, "size": 0.8, "speed": 0.3, "repeats": 3, "center": to(0, c0)})
        assert st == 200, r
        st, r = cl.call("/api/target", {"drone": 1, "xyz": to(1, (c0[0] + 0.4, c0[1] + 0.3))})
        assert st == 400 and any("where drone 0's marker is still going" in q for q in r["problems"]), r
        p1 = np.array(mc._target.get()[1])
        st, r = cl.call("/api/stream", {"drone": 1, "xyz": p1.tolist()})               # drag starts where it is
        assert st == 200, r
        st, r = cl.call("/api/stream", {"drone": 1, "xyz": to(1, (c0[0] + 0.2, c0[1]))})
        assert st == 400 and any("drone 0" in q for q in r["problems"]) and r["held"] is not None, r
        time.sleep(0.3)
        assert mc._target.modes()[1] == "stream" and np.linalg.norm(mc._target.full()[1, 3:]) == 0
        assert mc._target.modes()[0] == "path"
        st, r = cl.call("/api/hold", {"drone": 0})
        assert st == 200
        assert cl.call("/api/land", {"drones": None})[0] == 200
        assert mc.wait_idle(20)
    finally:
        poll.stop()
    s = cl.state()
    assert s["last_result"]["ok"], s["last_result"]
    assert not any(e["kind"] == "separation" for e in s["last_result"]["events"])


def test_two_drones_glide_gap_refused(tsrv2):
    """Audit MM1 (glidegap.py): drone 0 releases a drag far away (its marker glides there for seconds); a Go of
    drone 1 next to drone 0's release point must be refused at once (it used to be accepted: drone 0's marker was
    still near its start), and so must drone 0 gliding toward drone 1 (moving-marker separation 1.0 m)."""
    mc, cl, _ = tsrv2
    txy = np.array(cl.call("/api/config")[1]["takeoff_xy_room"])

    def to(i, room_xy, z=1.0):
        return [float(room_xy[0] - txy[i, 0]), float(room_xy[1] - txy[i, 1]), z]

    _ready(mc, cl)
    poll = Poller(cl, 20.0)
    try:
        _takeoff_to_policy(mc, cl, poll)
        u = (txy[1] - txy[0]) / np.linalg.norm(txy[1] - txy[0])
        D = float(np.linalg.norm(txy[1] - txy[0]))
        rel = txy[0] + u * (D - 1.1)                             # release point 1.1 m from drone 1
        st, r = cl.call("/api/stream", {"drone": 0, "xyz": to(0, rel), "end": True})
        assert st == 200, r
        time.sleep(0.3)
        m0 = mc._target.get()[0][:2] + txy[0]
        go1 = rel + u * 0.35                                     # 0.35 m from the release point, far from the marker
        assert np.linalg.norm(go1 - m0) > 0.9
        st, r = cl.call("/api/target", {"drone": 1, "xyz": to(1, go1)})
        assert st == 400 and any("where drone 0's marker is still going" in q for q in r["problems"]), r
        st, r = cl.call("/api/path", {"drone": 1, **CIRCLE, "size": 0.4, "speed": 0.2, "center": to(1, go1)})
        assert st == 400 and any("drone 0" in q for q in r["problems"]), r
        assert mc._target.modes()[1] == "point"
        assert _wait(lambda: mc._target.remaining(0) is None, 8.0)                  # drone 0's glide arrived
        # drone 0 gliding to 0.85 m from drone 1 (>= 0.7 point separation, < 1.0 moving): refused, marker brakes
        st, r = cl.call("/api/stream", {"drone": 0, "xyz": to(0, txy[1] - u * 0.85), "end": True})
        assert st == 400 and any(f"< {0.7 + MOVING_SEP_MARGIN:.1f} m" in q for q in r["problems"]), r
        assert cl.call("/api/land", {"drones": None})[0] == 200
        assert mc.wait_idle(20)
    finally:
        poll.stop()
    s = cl.state()
    assert s["last_result"]["ok"] and not any(e["kind"] == "separation" for e in s["last_result"]["events"])


def test_two_drones_moving_modes_need_a_velocity_aware_policy(tmp_path_factory):
    """Audit mm2: n = 2 with MLP #1 -> Drag live / Preset path refused with a clear message (Point & Go fine)."""
    mc, cl, httpd = _serve(["--sim", "--n", "2", "--seed", "0", "--policy", "models/fly/student.npz"], tmp_path_factory)
    try:
        c = cl.call("/api/config")[1]
        assert c["moving_modes_blocked"] and "velocity" in c["moving_modes_blocked"]
        for path, b in (("/api/stream", {"drone": 0, "xyz": [0, 0, 1.0]}),
                        ("/api/path", {"drone": 0, **CIRCLE, "center": [0, 0, 1.0]})):
            st, r = cl.call(path, b)
            assert st == 400 and "need a policy that sees the marker's velocity" in r["problems"][0], (path, r)
        st, r = cl.call("/api/predict", {"drone": 0, "path": {**CIRCLE, "center": [0.3, 0, 1.0]}})
        assert st == 200 and not r["ok"] and "velocity" in r["problems"][0]
    finally:
        httpd.shutdown()
        httpd.server_close()
        mc.close()
