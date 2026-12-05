"""Mission-control UI backend (ui/live.py, ui/server.py; plan-ui.md acceptance 2-7 and "Fix round 1").
Sim only, real-time pacing."""
from __future__ import annotations

import http.client
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from deploy.runner import load_flight, policy_metadata
from ui.live import LivePolicy, LiveTarget, Predictor, PredictorProcess, check_separation, check_target, target_box
from ui.server import TOKEN_PLACEHOLDER, build, make_server

LO = np.array([[-1.0, -1.0, -1.0]])
HI = np.array([[1.0, 1.0, 2.5]])


# ------------------------------------------------------------------------------------------------ units
def test_check_target_rejects_fence_margin_z_step():
    assert check_target([0.5, 0.2, 1.0], 0, LO, HI, prev=[0, 0, 0.4]) == []
    p = check_target([1.5, 0.0, 1.0], 0, LO, HI, prev=[0, 0, 0.4])
    assert len(p) == 1 and "outside the geofence" in p[0] and "x = 1.50" in p[0]
    p = check_target([0.8, 0.0, 1.0], 0, LO, HI, prev=[0, 0, 0.4])               # inside the fence, < 0.3 m to it
    assert len(p) == 1 and "within 0.3 m of the geofence" in p[0]
    assert check_target([0.7, -0.7, 1.0], 0, LO, HI) == []                       # exactly on the margin
    p = check_target([0.0, 0.0, 0.2], 0, LO, HI, prev=[0, 0, 0.4])
    assert len(p) == 1 and "training range" in p[0] and "z = 0.20" in p[0]
    p = check_target([0.0, 0.0, 2.1], 0, LO, HI, prev=[0, 0, 0.4])
    assert len(p) == 1 and "height" in p[0]
    p = check_target([0.0, 0.0, 2.0], 0, np.array([-1, -1, -1.0]), np.array([1, 1, 2.2]))   # ceiling margin
    assert len(p) == 1 and "within 0.3 m" in p[0]
    big_lo, big_hi = np.array([-9.0, -9, -1]), np.array([9.0, 9, 2.5])
    p = check_target([2.0, 1.8, 0.5], 0, big_lo, big_hi, prev=[0, 0, 0.4])
    assert len(p) == 1 and "step 2.69 m" in p[0]
    assert check_target([2.0, 1.8, 0.5], 0, big_lo, big_hi, prev=None) == []
    assert "finite" in check_target([np.nan, 0, 1], 0, LO, HI)[0]
    assert "[x, y, z]" in check_target([1, 2], 0, LO, HI)[0]
    lo, hi = target_box(LO, HI)
    assert np.allclose(lo, [[-0.7, -0.7, 0.3]]) and np.allclose(hi, [[0.7, 0.7, 2.0]])


def test_check_separation():
    E = np.array([[-0.93, -0.70, 0.4], [0.89, 0.57, 0.4]])
    T = np.array([[-0.9, 1.1, 0.8], [np.nan, np.nan, np.nan]])
    assert check_separation(1, [1.0, -0.6], E, T) == []
    p = check_separation(1, [-0.5, 1.0], E, T)
    assert any("drone 0's target" in q for q in p)
    p = check_separation(1, [-1.15, 0.1], E, T)                                 # crosses drone 0's path
    assert len(p) == 1 and "paths cross" in p[0] and "drone 0" in p[0]
    p = check_separation(1, [-0.6, -0.3], E, None)                              # near drone 0's position
    assert any("drone 0's current position" in q for q in p)
    p = check_separation(1, [-1.1, -1.1], E, None)                              # path over drone 0
    assert any("passes" in q and "from drone 0" in q for q in p)
    assert check_separation(0, [0.0, 0.0], E[:1], None) == []


def test_live_target_and_policy():
    from runtime.expert import PositionExpert
    t = LiveTarget(2, [0, 0, 0.4])
    ref = t(0.0, None)
    t.set(1, [0.5, 0.0, 0.8])
    assert np.allclose(ref, [[0, 0, 0.4], [0, 0, 0.4]])                   # earlier reads are not mutated
    assert np.allclose(t(1.0, None), [[0, 0, 0.4], [0.5, 0, 0.8]])
    assert t.points(2).shape == (1, 2, 3)
    assert t.as_list()["set"][0][1:] == [1, [0.5, 0.0, 0.8]]
    with pytest.raises(ValueError):
        t.set(0, [np.inf, 0, 0])
    ex = PositionExpert(2, hz=100.0)
    lp = LivePolicy(ex, 2)
    assert policy_metadata(lp)[0] == policy_metadata(ex)[0]                # the runner's metadata check sees through
    assert lp.firmware == ex.firmware and lp.hz == ex.hz
    f0 = lp.finished
    lp.request_land(1)
    assert f0.tolist() == [False, False] and lp.finished.tolist() == [False, True]
    ths = [threading.Thread(target=lp.request_land, args=(i,)) for i in (0, 1) * 50]
    [th.start() for th in ths]
    [th.join() for th in ths]
    assert lp.finished.all()


def test_predict_offline_rollout():
    pr = Predictor("expert", takeoff_height=0.4)
    r = pr.predict(None, [0.8, 0.0, 0.6], seconds=4.0)
    assert r["start"]["from"] == "takeoff_hover" and np.allclose(r["path"][0], [0, 0, 0.4])
    assert r["hz"] == 50.0 and len(r["path"]) == 201
    v = r["verdict"]
    assert v["reached_10cm"] and not v["crashed"] and 0.3 < v["time_to_10cm"] < 3.0 and v["final_err"] < 0.15
    assert v["final_err_true"] == v["final_err"] and v["final_err_est"] < 0.10 and v["holds_10cm_est"]
    assert 0.3 < v["time_to_10cm_est"] < 3.0
    lg = np.array([0.3, -0.2, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.9])
    r = pr.predict(lg, [0.3, -0.2, 1.0], seconds=2.0)
    assert r["start"]["from"] == "estimate" and np.allclose(r["path"][0], [0.3, -0.2, 1.0])
    assert r["verdict"]["max_tilt_deg"] < 30
    assert pr.predict(lg, [0.3, -0.2, 1.0], seconds=2.0)["path"] == r["path"]          # deterministic per seed
    r = pr.predict(None, [0.8, 0.0, 0.6], seconds=0.6)                                 # too short to settle
    assert not r["verdict"]["holds_10cm_est"]


def test_predictor_worker_restarts_and_drops_stale_replies():
    pp = PredictorProcess("expert")
    try:
        a = pp.predict(None, [0.5, 0.0, 0.8], seconds=1.0)
        assert a["start"]["from"] == "takeoff_hover"
        pp._proc.kill()                                                   # crashed worker -> respawned
        pp._proc.wait(2)
        b = pp.predict(None, [0.5, 0.0, 0.8], seconds=1.0)
        assert pp.restarts == 1 and b["path"] == a["path"]
        with pytest.raises(RuntimeError, match="restarted"):              # hung worker: timeout -> killed, new one
            pp.predict(None, [0.5, 0.0, 0.8], seconds=15.0, timeout=0.01)
        assert pp.restarts == 2
        lg = np.array([0.2, 0.1, 0.9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3.9])
        c = pp.predict(lg, [0.2, 0.1, 1.2], seconds=1.0)                  # its own answer, not the timed-out one
        assert c["start"]["from"] == "estimate" and np.allclose(c["path"][0], [0.2, 0.1, 0.9])
    finally:
        pp.close()


# ------------------------------------------------------------------------------------------------ refusals
class _NoRadio:
    def __init__(self, *a, **k):
        raise AssertionError("cflib/USB touched")


@pytest.fixture
def no_radio(monkeypatch):
    import deploy.cflib_link as cl
    monkeypatch.setattr(cl, "CflibLink", _NoRadio)
    monkeypatch.setattr(cl, "init_drivers", _NoRadio)


URI = "radio://0/80/2M/E7E7E7E701"
ROOM = ["--room", "-2", "2", "-2", "2", "2.5", "--margin", "0.5"]


@pytest.mark.parametrize("argv, msg", [
    (["--uris", URI, "--takeoff-xy", "0", "0"], "--room"),
    (["--uris", URI, "--room", "-2", "2", "-2", "2", "2.5", "--margin", "0.5"], "--takeoff-xy"),
    (["--uris", URI, "--room", "-2", "2", "-2", "2", "2.5", "--margin", "0.4", "--takeoff-xy", "0", "0"], "--margin"),
    (["--sim", "--margin", "0.3"], "--margin"),
])
def test_hardware_refusals_exit(no_radio, argv, msg):
    with pytest.raises(SystemExit) as e:
        build(argv)
    assert msg in str(e.value.code)


def test_hardware_bad_uri_refused(no_radio, capsys):
    rc = build(["--uris", "radio://0/80/2M/E7E7E7E701", "usb://0", *ROOM, "--takeoff-xy", "0", "-0.6", "0", "0.6"])
    assert rc == 2 and "not a Crazyradio URI: usb://0" in capsys.readouterr().err


def test_hardware_without_terminal_refused(no_radio, capsys):
    """KeyboardKillSwitch reads nothing without a tty (pytest's stdin is not one): refuse unless --no-keyboard."""
    rc = build(["--uris", URI, *ROOM, "--takeoff-xy", "0", "0"])
    assert rc == 2 and "interactive terminal" in capsys.readouterr().err


def test_geometry_and_metadata_refused(capsys, tmp_path):
    # takeoff point 0.6 m from a 1 m wall with margin 0.5: clearance 0.1 m < 0.3 m (same check as deploy.fly)
    rc = build(["--sim", "--n", "1", "--room", "-1", "1", "-1", "1", "2.5", "--margin", "0.5", "--takeoff-xy", "0.6",
                "0", "--quiet", "--out", str(tmp_path)])
    assert rc == 2 and "takeoff point too close" in capsys.readouterr().err
    # MLP trained at 100 Hz flown at 50 Hz: policy metadata mismatch
    rc = build(["--sim", "--n", "1", "--policy", "models/fly/student.npz", "--rate", "50", "--quiet",
                "--out", str(tmp_path)])
    assert rc == 2 and "policy trained at 100 Hz" in capsys.readouterr().err
    rc = build(["--sim", "--n", "1", "--policy", "no/such/model.npz", "--quiet"])
    assert rc == 2 and "FileNotFoundError" in capsys.readouterr().err
    rc = build(["--sim", "--n", "1", "--height", "2.4", "--quiet", "--out", str(tmp_path)])
    assert rc == 2 and "--height 2.4" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ live server (sim)
class Client:
    """What the page does: token from index.html, a per-window client id, JSON POSTs."""

    def __init__(self, port, token, cid="winA"):
        self.base = f"http://127.0.0.1:{port}"
        self.token, self.cid = token, cid

    def call(self, path, body=None, timeout=30, cid=None):
        data = None if body is None else json.dumps(body).encode()
        h = {"Content-Type": "application/json", "X-CF-Token": self.token, "X-CF-Client": cid or self.cid}
        req = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST", headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if path.startswith("/api/") else raw)
        except urllib.error.HTTPError as e:
            raw = e.read()
            return e.code, (json.loads(raw) if raw[:1] == b"{" else raw)

    def state(self, cid=None):
        return self.call("/api/state", cid=cid)[1]


def raw(port, method, path, headers, body=b""):
    """A request with exactly these headers (http.client adds Host unless given; skip_host when we set it)."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.putrequest(method, path, skip_host="Host" in headers, skip_accept_encoding=True)
    for k, v in headers.items():
        c.putheader(k, v)
    if body or method == "POST":
        c.putheader("Content-Length", str(len(body)))
    c.endheaders(body)
    r = c.getresponse()
    out = r.status, dict(r.getheaders()), r.read()
    c.close()
    return out


class Poller:
    """/api/state at 20 Hz in the background (what the page does)."""

    def __init__(self, cl, hz=20.0, cid=None):
        self.cl, self.dt, self.cid = cl, 1.0 / hz, cid
        self.last = None
        self.n = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            t = time.perf_counter()
            self.last = self.cl.state(self.cid)
            self.n += 1
            self._stop.wait(max(0.0, self.dt - (time.perf_counter() - t)))

    def stop(self):
        self._stop.set()
        self._th.join(2)


def _serve(argv, tmp_path_factory):
    out = tmp_path_factory.mktemp("ui_flights")
    # pinned to the pre-2026-12-05 flight profile these tests were written for (the CLI now defaults to a fast
    # takeoff to 0.9 m, a 2.5 s landing and an 8 cm motor cutoff)
    mc = build([*argv, "--quiet", "--out", str(out), "--takeoff-duration", "1.5", "--takeoff-height", "0.4",
                "--land-duration", "0", "--land-cutoff", "0"],
               sim_world_kwargs={"estimator_settle_s": 0.1})
    assert not isinstance(mc, int)
    mc.predictor.predict(None, [0, 0, 0.4], seconds=0.3)          # worker up + warm
    httpd = make_server(mc, 0)
    th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    return mc, Client(httpd.server_address[1], mc.token), httpd


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    mc, cl, httpd = _serve(["--sim", "--n", "1", "--seed", "3"], tmp_path_factory)
    yield mc, cl, httpd
    httpd.shutdown()
    httpd.server_close()
    mc.close()


def _wait(pred, timeout, dt=0.02):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        v = pred()
        if v:
            return v
        time.sleep(dt)
    return None


def _ready(mc, cl):
    """Idle, respawned sim; returns once the server would accept a takeoff."""
    assert mc.wait_idle(30)
    s = cl.state()
    if not s["can_takeoff"]:
        assert cl.call("/api/reset", {})[0] == 200
        s = cl.state()
    assert s["can_takeoff"], s["blocked"]
    return s


def _takeoff_to_policy(mc, cl, poller=None, cid=None):
    st, r = cl.call("/api/takeoff", {"drones": None}, cid=cid)
    assert st == 200 and r["ok"], r
    assert cl.call("/api/takeoff", {})[0] == 409                           # already flying
    get = (lambda: poller.last) if poller else (lambda: cl.state(cid))
    s = _wait(lambda: (lambda s: s if s and all(p == "policy" for p in s["phase"]) else None)(get()), 20)
    assert s is not None, "no handover to the policy"
    return s


def test_server_basics(srv):
    mc, cl, httpd = srv
    assert httpd.server_address[0] == "127.0.0.1"
    st, c = cl.call("/api/config")
    assert st == 200 and c["mode"] == "sim" and c["n"] == 1 and c["z_range"] == [0.3, 2.0] and c["max_step"] == 2.5
    assert len(c["fence_lo"]) == 1 and len(c["takeoff_xy_room"]) == 1 and c["room"]["height"] == 3.0
    assert c["target_margin"] == 0.3 and c["min_separation"] == 0.7 and c["terminal_kill"] is False
    assert np.allclose(np.array(c["target_lo"])[:, :2], np.array(c["fence_lo"])[:, :2] + 0.3)
    assert np.allclose(np.array(c["target_hi"])[:, 2], np.minimum(np.array(c["fence_hi"])[:, 2] - 0.3, 2.0))
    s = cl.state()
    assert s["flying"] is False and s["phase"] == ["idle"] and s["drones"][0]["truth"] is not None
    assert s["controller"] is None and s["needs_mark_confirm"] is False
    assert s["drones"][0]["age_ms"] is not None and s["drones"][0]["age_ms"] < 100     # world keeps stepping
    assert cl.call("/api/nope")[0] == 404
    assert cl.call("/api/target", {"drone": 0, "xyz": [0, 0, 1]})[0] == 400            # not flying
    assert cl.call("/api/target", {"drone": 5, "xyz": [0, 0, 1]})[0] == 400
    assert cl.call("/api/land", {})[0] == 409
    mid = ((np.array(c["target_lo"][0]) + np.array(c["target_hi"][0])) / 2)[:2].tolist() + [0.8]
    st, p = cl.call("/api/predict", {"drone": 0, "xyz": mid})                         # allowed on the ground
    assert st == 200 and p["ok"], p
    assert p["start"]["from"] == "takeoff_hover" and p["verdict"]["holds_10cm_est"]
    assert {"final_err_est", "final_err_true", "time_to_10cm_est"} <= set(p["verdict"])
    st, p = cl.call("/api/predict", {"drone": 0, "xyz": [0.0, 0.0, 2.4]})
    assert st == 200 and not p["ok"] and any("height" in q for q in p["problems"]) and p["path"]
    st, body = cl.call("/../plan-ui.md")
    assert st == 404
    st, page = cl.call("/")                                                            # token inside the page
    assert st == 200 and TOKEN_PLACEHOLDER not in page
    if b"cf-token" in page:
        assert mc.token.encode() in page


def test_strict_request_parsing(srv):
    mc, cl, _ = srv
    for body in ({"drone": True, "xyz": [0, 0, 1]}, {"drone": 0, "xyz": ["0.5", "0", "1"]},
                 {"drone": 0, "xyz": [0, 0, True]}, {"xyz": [0, 0, 1]}, {"drone": 0},
                 {"drone": 0, "xyz": [0, 0, [1]]}, {"drone": 0.0, "xyz": [0, 0, 1]},
                 {"drone": 0, "xyz": [0, 0, 1], "seconds": "6"}):
        st, r = cl.call("/api/predict", body)
        assert st == 400 and r["problems"], (body, r)
    assert cl.call("/api/land", {"drones": [True]})[0] == 400
    assert cl.call("/api/takeoff", {"confirm_on_marks": "yes"})[0] == 400
    st, _, r = raw(httpd_port(cl), "POST", "/api/takeoff", {"Content-Type": "application/json",
                                                            "X-CF-Token": mc.token}, b"{}")      # no X-CF-Client
    assert st == 400 and b"X-CF-Client" in r
    st, _, r = raw(httpd_port(cl), "POST", "/api/predict", {"Content-Type": "application/json",
                                                            "X-CF-Token": mc.token}, b"[1, 2]")
    assert st == 400 and b"JSON object" in r
    st, _, r = raw(httpd_port(cl), "GET", "/api/state", {"X-CF-Token": mc.token, "X-CF-Client": "bad id!"})
    assert st == 400
    assert not mc._flying


def httpd_port(cl):
    return int(cl.base.rsplit(":", 1)[1])


def test_cross_origin_requests_refused(srv):
    """Audit B1 reproductions: none may have any effect."""
    mc, cl, _ = srv
    _ready(mc, cl)
    port = httpd_port(cl)
    host = f"127.0.0.1:{port}"
    n_pk = len(mc.world.packets[0])
    j = {"Content-Type": "application/json"}
    tok = {"X-CF-Token": mc.token, "X-CF-Client": "evil"}
    cases = [
        ("text/plain no-cors POST", "POST", "/api/takeoff",
         {"Content-Type": "text/plain;charset=UTF-8", "Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"},
         403),
        ("form POST, Origin null", "POST", "/api/land",
         {"Content-Type": "application/x-www-form-urlencoded", "Origin": "null"}, 403),
        ("text/plain with token", "POST", "/api/takeoff", {"Content-Type": "text/plain;charset=UTF-8", **tok}, 415),
        ("form with token", "POST", "/api/takeoff", {"Content-Type": "application/x-www-form-urlencoded", **tok}, 415),
        ("Origin evil + token", "POST", "/api/takeoff", {**j, **tok, "Origin": "http://evil.example"}, 403),
        ("Origin null + token", "POST", "/api/takeoff", {**j, **tok, "Origin": "null"}, 403),
        ("Origin other port", "POST", "/api/takeoff", {**j, **tok, "Origin": "http://127.0.0.1:8790"}, 403),
        ("spoofed Host (rebinding)", "POST", "/api/takeoff", {**j, **tok, "Host": f"attacker.example:{port}"}, 403),
        ("spoofed Host GET state", "GET", "/api/state", {**tok, "Host": f"attacker.example:{port}"}, 403),
        ("spoofed Host GET page", "GET", "/", {"Host": f"attacker.example:{port}"}, 403),
        ("no token", "POST", "/api/takeoff", {**j, "X-CF-Client": "x"}, 403),
        ("wrong token", "POST", "/api/takeoff", {**j, "X-CF-Token": "nope", "X-CF-Client": "x"}, 403),
        ("no token GET state", "GET", "/api/state", {}, 403),
        ("estop cross-origin", "POST", "/api/estop", {**j, **tok, "Origin": "http://evil.example"}, 403),
        ("estop no token", "POST", "/api/estop", {"Content-Type": "text/plain"}, 403),
        ("reset no token", "POST", "/api/reset", j, 403),
        ("preflight", "OPTIONS", "/api/takeoff", {"Origin": "http://evil.example",
                                                   "Access-Control-Request-Method": "POST",
                                                   "Access-Control-Request-Headers": "x-cf-token"}, 403),
    ]
    for name, method, path, h, want in cases:
        st, hdr, body = raw(port, method, path, h, b'{"drones":null}' if method == "POST" else b"")
        assert st == want, (name, st, body)
        assert not any(k.lower().startswith("access-control-") for k in hdr), name
    time.sleep(0.3)
    s = cl.state()
    assert not mc._flying and s["phase"] == ["idle"] and s["estopped"] is None and s["can_takeoff"]
    assert len(mc.world.packets[0]) == n_pk and not mc.world.fw[0].estopped        # nothing reached the drone
    assert any(e["action"] == "request refused" for e in s["events"])
    # the legitimate page: same origin, localhost spelling, token
    st, _, _ = raw(port, "GET", "/api/state", {**tok, "Host": f"localhost:{port}", "Origin": f"http://localhost:{port}"})
    assert st == 200
    st, _, _ = raw(port, "GET", "/api/config", {**tok, "Host": host, "Origin": f"http://{host}"})
    assert st == 200


def test_estop_malformed_requests_still_stop(srv):
    """Audit m2: the e-stop fires before (and without) reading the body."""
    mc, cl, _ = srv
    port = httpd_port(cl)
    for cl_header, body in (("abc", b""), ("50", b"{}")):
        _ready(mc, cl)
        s = socket.create_connection(("127.0.0.1", port), timeout=3)
        t0 = time.perf_counter()
        s.sendall(f"POST /api/estop HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-CF-Token: {mc.token}\r\n"
                  f"Content-Type: application/json\r\nContent-Length: {cl_header}\r\n\r\n".encode() + body)
        resp = s.recv(4096)
        dt = time.perf_counter() - t0
        s.close()
        assert resp.startswith(b"HTTP/1.0 200"), resp[:80]
        assert dt < 0.5, dt                                                  # not waiting for the missing 48 bytes
        assert _wait(lambda: mc.world.fw[0].estopped, 1.0)
        assert cl.state()["phase"] == ["estopped"]
    assert cl.call("/api/reset", {})[0] == 200


def test_estop_wins_race_with_takeoff(srv):
    """Audit m1: an E-STOP that arrives while /api/takeoff is being processed must not let motors start."""
    mc, cl, _ = srv
    # (a) the stop lands inside takeoff() (where gc.collect / ticker join take time): no flight at all
    _ready(mc, cl)
    mc._test_hook = lambda where: cl.call("/api/estop", {}, cid="winB")
    try:
        st, r = cl.call("/api/takeoff", {})
    finally:
        mc._test_hook = None
    assert st == 409 and "e-stopped" in r["problems"][0], r
    assert not mc._flying and not any(p[1] == 8 for p in mc.world.packets[0])       # no HL packet at all
    # (b) the stop lands right after takeoff() returned (runner still in preflight): e-stop only, nothing else sent
    assert cl.call("/api/reset", {})[0] == 200
    _ready(mc, cl)
    st, r = cl.call("/api/takeoff", {})
    assert st == 200
    assert cl.call("/api/estop", {}, cid="winB")[0] == 200
    assert mc.wait_idle(15)
    ports = {p[1] for p in mc.world.packets[0]}
    assert ports == {9}, ports                                       # only supervisor e-stop packets
    s = cl.state()
    assert s["phase"] == ["estopped"] and s["last_result"]["final_phase"] == ["estopped"]
    assert cl.call("/api/reset", {})[0] == 200


def test_flight_via_http_targets_and_loop_timing(srv):
    """Acceptance 1, 2, 6: rejected targets change nothing; a 1 m Go reaches 0.15 m in 6 s; land -> landed; and the
    control loop keeps overruns 0 / lateness p99 < 2 ms with the page polling at 20 Hz and Previews running."""
    mc, cl, _ = srv
    _ready(mc, cl)
    lo, hi = np.array(mc.fence_lo[0]), np.array(mc.fence_hi[0])
    poll = Poller(cl, 20.0)
    stop_pred = threading.Event()
    preds = []
    try:
        s = _takeoff_to_policy(mc, cl, poll)
        assert s["controller"] == "winA"
        est = np.array(s["drones"][0]["est"])
        before = mc._target.get().copy()
        # --- rejections: fence, fence margin, z range, step > 2.5 m; nothing may change
        far = [lo[k] + 0.35 if est[k] - lo[k] > hi[k] - est[k] else hi[k] - 0.35 for k in (0, 1)] + [1.9]
        assert np.linalg.norm(np.array(far) - est) > 2.5                  # farthest target-box corner: pure step case
        rej = {"fence": [hi[0] + 0.3, est[1], 0.6], "margin": [hi[0] - 0.1, est[1], 0.6],
               "z_low": [est[0], est[1], 0.2], "z_high": [est[0], est[1], 2.2], "step": far}
        words = {"fence": "outside the geofence", "margin": "within 0.3 m", "z_low": "training range",
                 "z_high": "training range", "step": "step"}
        for kind, xyz in rej.items():
            st, r = cl.call("/api/target", {"drone": 0, "xyz": [float(v) for v in xyz]})
            assert st == 400 and not r["ok"] and r["problems"], (kind, r)
            assert any(words[kind] in p for p in r["problems"]), (kind, r["problems"])
            assert kind not in ("step", "margin") or len(r["problems"]) == 1, r["problems"]
            assert np.array_equal(mc._target.get(), before), kind
        # --- another window may watch but not steer
        st, r = cl.call("/api/target", {"drone": 0, "xyz": est.tolist()}, cid="winB")
        assert st == 409 and "another window" in r["problems"][0] and r["controller"] == "winA"
        assert cl.call("/api/land", {}, cid="winB")[0] == 409
        # --- Go: 1 m away, inside the target box, z in range
        for d in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]):
            tgt = est + np.array(d, float) * 0.8
            tgt[2] = est[2] + 0.6
            if np.all(tgt > lo + 0.35) and np.all(tgt < hi - 0.35):
                break
        assert abs(np.linalg.norm(tgt - est) - 1.0) < 1e-9

        def predict_loop():
            while not stop_pred.is_set():
                t = time.perf_counter()
                st, p = cl.call("/api/predict", {"drone": 0, "xyz": tgt.tolist()})
                preds.append((st, time.perf_counter() - t, p.get("ok")))

        pth = threading.Thread(target=predict_loop, daemon=True)
        pth.start()
        st, r = cl.call("/api/target", {"drone": 0, "xyz": tgt.tolist()})
        assert st == 200 and r["ok"], r
        t_go = time.monotonic()
        reached = _wait(lambda: (lambda s: s if s and s["drones"][0]["err_est"] is not None
                                 and np.linalg.norm(np.array(s["drones"][0]["est"]) - tgt) < 0.15 else None)(poll.last),
                        6.0, 0.01)
        t_reach = time.monotonic() - t_go
        assert reached is not None, f"estimate not within 0.15 m of {tgt} in 6 s: {poll.last['drones'][0]}"
        time.sleep(1.5)                                    # hold there while Previews keep running
        s = poll.last
        assert np.linalg.norm(np.array(s["drones"][0]["est"]) - tgt) < 0.15
        stop_pred.set()
        pth.join(10)
        assert cl.call("/api/land", {"drones": None})[0] == 200
        assert mc.wait_idle(20)
    finally:
        stop_pred.set()
        poll.stop()
    s = cl.state()
    assert s["phase"] == ["landed"] and not s["flying"] and s["controller"] is None
    # landed 1 m from its mark: the next takeoff is refused until Reset (sim: TRUE position, audit m4)
    assert not s["can_takeoff"] and "not on the takeoff mark" in s["blocked"] and "true position" in s["blocked"]
    res = s["last_result"]
    assert res["ok"], res
    assert len(preds) >= 10 and all(p[0] == 200 and p[2] for p in preds), preds[:3]
    A, meta = load_flight(res["dir"])
    st = meta["stats"]
    print(f"\nGo reached 0.15 m in {t_reach:.2f} s; {poll.n} polls, {len(preds)} previews (mean "
          f"{np.mean([p[1] for p in preds]) * 1e3:.0f} ms); lateness p50 {st['lateness_s']['p50'] * 1e3:.3f} p99 "
          f"{st['lateness_s']['p99'] * 1e3:.3f} max {st['lateness_s']['p100'] * 1e3:.3f} ms; overruns {st['overruns']}")
    assert st["overruns"] == 0 and st["lateness_s"]["p99"] < 0.002
    # the policy only ever saw the hover target and the accepted one (rejected targets never reached the loop)
    tg = A["target"][:, 0]
    tg = tg[np.all(np.isfinite(tg), axis=1)]
    uniq = np.unique(np.round(tg, 6), axis=0)
    assert len(uniq) == 2 and np.allclose(sorted(map(tuple, uniq)), sorted([tuple(before[0]), tuple(tgt)]), atol=1e-6)
    assert meta["ui"]["targets"]["set"][0][1] == 0 and np.allclose(meta["ui"]["targets"]["set"][0][2], tgt)
    assert any("client winA" in e["reason"] for e in meta["ui"]["events"])          # attributable


def test_estop_fast_while_predict_runs(srv):
    """Acceptance 3: E-STOP -> phase 'estopped' within 100 ms, also while a Preview is computing; any window may."""
    mc, cl, _ = srv
    _ready(mc, cl)
    _takeoff_to_policy(mc, cl)
    busy = threading.Event()
    stop = threading.Event()

    def predict_loop():
        while not stop.is_set():
            busy.set()
            cl.call("/api/predict", {"drone": 0, "xyz": [0.3, 0.0, 1.0], "seconds": 15.0})

    th = threading.Thread(target=predict_loop, daemon=True)
    th.start()
    assert busy.wait(2)
    time.sleep(0.03)                                       # a 15 s rollout (~120 ms) is now in progress
    t0 = time.perf_counter()
    st, r = cl.call("/api/estop", {}, cid="winB")          # not the controller: e-stop is always accepted
    s = _wait(lambda: (lambda s: s if s["phase"] == ["estopped"] else None)(mc.state()), 1.0, 0.001)
    dt = time.perf_counter() - t0
    stop.set()
    assert st == 200 and r["ok"] and s is not None
    print(f"\ne-stop: request -> phase estopped {dt * 1e3:.1f} ms (dispatch {r['dispatch_ms']} ms)")
    assert dt < 0.100
    assert mc.wait_idle(10)
    th.join(5)
    s = cl.state()
    assert s["phase"] == ["estopped"] and not s["can_takeoff"] and "e-stopped" in s["blocked"]
    assert mc.world.fw[0].estopped                         # the supervisor e-stop packet reached the drone
    assert cl.call("/api/takeoff", {})[0] == 409
    # e-stop with nothing flying: links e-stopped directly, phase shows it, reset clears it
    assert cl.call("/api/reset", {})[0] == 200
    s = cl.state()
    assert s["can_takeoff"] and s["phase"] == ["idle"] and not mc.world.fw[0].estopped
    assert cl.call("/api/estop", {})[0] == 200
    assert _wait(lambda: mc.world.fw[0].estopped, 1.0)
    s = cl.state()
    assert s["phase"] == ["estopped"] and not s["can_takeoff"]
    assert cl.call("/api/reset", {})[0] == 200 and cl.state()["can_takeoff"]


def test_heartbeat_only_from_the_controller(srv):
    """Acceptance 4 + fix round 1: only the controlling window's polls keep the flight alive; take_control moves it."""
    mc, cl, _ = srv
    _ready(mc, cl)
    _takeoff_to_policy(mc, cl, cid="winA")
    # winB takes control (explicitly); from now on winA's polls no longer count
    est = cl.state("winB")["drones"][0]["est"]
    st, r = cl.call("/api/target", {"drone": 0, "xyz": est[:2] + [0.5], "take_control": True}, cid="winB")
    assert st == 200, r
    assert cl.state("winA")["controller"] == "winB"
    cl.state("winB")
    t_last = time.monotonic()                              # winB's last poll
    poll = Poller(cl, 20.0, cid="winA")                    # a second window keeps polling: must NOT keep it alive
    try:
        s = _wait(lambda: (lambda s: s if s and s["phase"][0] in ("hl_land", "landed") else None)(poll.last), 4.0)
        dt = time.monotonic() - t_last
    finally:
        poll.stop()
    assert s is not None and 2.0 <= dt < 3.0, dt
    assert any(e["kind"] == "ui" and "heartbeat" in e["reason"] for e in s["events"])
    assert mc.wait_idle(15)
    s = mc.state()
    assert s["phase"] == ["landed"] and s["last_result"]["ok"]


# ------------------------------------------------------------------------------------------------ two drones
ROOM_XY = np.array([[-0.928, -0.697], [0.885, 0.572]])      # SimWorld(2, seed=0) spawn (room frame)


@pytest.fixture(scope="module")
def srv2(tmp_path_factory):
    mc, cl, httpd = _serve(["--sim", "--n", "2", "--seed", "0"], tmp_path_factory)
    yield mc, cl, httpd
    httpd.shutdown()
    httpd.server_close()
    mc.close()


def test_two_drones_separation_and_margin(srv2):
    """Fix round 1 item 5 (audit M3): targets / paths closer than 0.7 / 0.5 m to the other drone are refused."""
    mc, cl, _ = srv2
    c = cl.call("/api/config")[1]
    txy = np.array(c["takeoff_xy_room"])
    assert np.allclose(txy, ROOM_XY, atol=0.01), txy                      # the geometry below assumes this spawn
    assert len(c["target_lo"]) == 2 and c["min_separation"] == 0.7

    def to(i, room_xy, z=0.8):                                            # room x/y -> drone i's takeoff frame
        return [float(room_xy[0] - txy[i, 0]), float(room_xy[1] - txy[i, 1]), z]

    _ready(mc, cl)
    poll = Poller(cl, 20.0)
    try:
        _takeoff_to_policy(mc, cl, poll)
        st, r = cl.call("/api/target", {"drone": 0, "xyz": to(0, (-0.9, 1.1))})
        assert st == 200, r
        # drone 0 is now crossing the room in +y; drone 1 may not go near its target nor across its path
        st, r = cl.call("/api/target", {"drone": 1, "xyz": to(1, (-0.5, 1.0))})
        assert st == 400 and any("drone 0's target" in p for p in r["problems"]), r
        st, r = cl.call("/api/target", {"drone": 1, "xyz": to(1, (-1.15, 0.1))})
        assert st == 400 and any("paths cross" in p and "drone 0" in p for p in r["problems"]), r
        st, p = cl.call("/api/predict", {"drone": 1, "xyz": to(1, (-1.15, 0.1))})
        assert st == 200 and not p["ok"] and any("paths cross" in q for q in p["problems"]) and p["path"]
        st, r = cl.call("/api/target", {"drone": 1, "xyz": to(1, (1.35, 0.57))})      # 0.15 m inside the fence
        assert st == 400 and any("within 0.3 m of the geofence" in p for p in r["problems"]), r
        assert np.allclose(mc._target.get()[1], [0, 0, mc.hover_height])
        st, r = cl.call("/api/target", {"drone": 1, "xyz": to(1, (1.0, -0.6))})
        assert st == 200, r
        time.sleep(3.0)
        s = poll.last
        for i, goal in ((0, (-0.9, 1.1)), (1, (1.0, -0.6))):
            assert np.linalg.norm(np.array(s["drones"][i]["est"]) - to(i, goal)) < 0.15, (i, s["drones"][i])
        assert cl.call("/api/land", {"drones": None})[0] == 200
        assert mc.wait_idle(20)
    finally:
        poll.stop()
    s = cl.state()
    assert s["phase"] == ["landed", "landed"] and s["last_result"]["ok"], s["last_result"]
    assert not any(e["kind"] == "separation" for e in s["last_result"]["events"])


# ------------------------------------------------------------------------------------------------ hardware rules
def test_hardware_second_takeoff_needs_marks_confirmed():
    from deploy.link import MonotonicClock, Sample
    from deploy.safety import RoomConfig
    from runtime.expert import PositionExpert
    from ui.live import LivePolicy as _LP  # noqa: F401
    from ui.server import ApiError, MissionControl

    class FakeLink:
        name, uri, lost = "cf0", "radio://0/80/2M/E7E7E7E701", None

        def __init__(self):
            self.log = np.zeros(13)

        def latest_sample(self):
            return Sample(self.log.copy(), 0.0, 0.0)

        def drain_samples(self):
            return []

        def emergency_stop(self):
            self.estopped = True

        def close(self):
            pass

    L = FakeLink()
    mc = MissionControl(mode="hardware", n=1, policy=PositionExpert(1), policy_spec="expert", rate_hz=100.0,
                        room=RoomConfig(x=(-2, 2), y=(-2, 2), height=2.5, margin_xy=0.5), takeoff_xy=[[0, 0]],
                        links=[L], clock=MonotonicClock(), runner_kw={"takeoff_height": 0.4}, hover_height=0.4,
                        max_flight_s=60.0, predictor=object(), verbose=False)
    try:
        assert mc._blocked() is None and not mc.needs_mark_confirm()     # first flight: placed on the mark
        assert mc.config()["terminal_kill"] is False
        mc._flights = 1
        assert mc.needs_mark_confirm() and mc.state()["needs_mark_confirm"]
        L.log[0:2] = [0.1, -0.1]
        assert mc._blocked() is None
        with pytest.raises(ApiError) as e:                                # estimate looks fine: still ask the human
            mc.takeoff(client="winA")
        assert e.value.status == 409 and e.value.extra == {"needs_mark_confirm": True}
        L.log[0:2] = [0.6, 0.2]
        assert "not on the takeoff mark" in mc._blocked() and "estimate" in mc._blocked()
        mc.estop("test")                                      # idle e-stop on hardware: latched until restart
        assert "power-cycle" in mc._blocked() and mc.state()["phase"] == ["estopped"]
        assert _wait(lambda: getattr(L, "estopped", False), 1.0)
    finally:
        mc.close()


def test_two_drone_server_config(tmp_path):
    mc = build(["--sim", "--n", "2", "--quiet", "--out", str(tmp_path)], sim_world_kwargs={"estimator_settle_s": 0.1})
    try:
        c = mc.config()
        assert c["n"] == 2 and len(c["fence_lo"]) == 2 and len(c["takeoff_xy_room"]) == 2
        s = mc.state()
        assert len(s["drones"]) == 2 and s["phase"] == ["idle", "idle"]
        r = mc.predict(1, [0.3, 0.3, 0.8], seconds=1.0)
        assert r["path"] and r["start"]["from"] == "takeoff_hover"
    finally:
        mc.close()


# ------------------------------------------------------------------------------------------------ fix round 2
def _refused_from(events, origin):
    """Refused requests from ``origin`` represented by ui events (a logged one names it as 'origin X'; a summary
    'N more request(s) refused ... (origin: X xN, ...)' counts N)."""
    n = 0
    for e in events:
        if e["action"] != "request refused":
            continue
        m = re.search(re.escape(origin) + r" x(\d+)", e["reason"])
        if m:
            n += int(m.group(1))
        elif f"origin {origin}]" in e["reason"]:
            n += 1
    return n


def test_refused_request_flood_is_bounded(srv):
    """R1: 2000 refused requests during a flight -> a handful of coalesced events, meta.json bounded, the page's event
    log still shows the runner's events; the per-flight ui event list has a hard cap."""
    from ui.server import MAX_FLIGHT_UI_EVENTS, REFUSALS_SHOWN
    mc, cl, _ = srv
    _ready(mc, cl)
    port = httpd_port(cl)
    poll = Poller(cl, 20.0)
    try:
        _takeoff_to_policy(mc, cl, poll)
        sent = [0] * 8
        resets = [0] * 8

        def flood(k):
            while sent[k] < 250:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    c.request("POST", "/api/takeoff", body=b"{}",
                              headers={"Content-Type": "text/plain", "Origin": "http://evil.example"})
                    r = c.getresponse()
                    r.read()
                except ConnectionError:                        # backlog full under the flood: retry
                    resets[k] += 1
                    continue
                finally:
                    c.close()
                assert r.status == 403
                sent[k] += 1

        t0 = time.perf_counter()
        ths = [threading.Thread(target=flood, args=(k,)) for k in range(8)]
        [th.start() for th in ths]
        [th.join(60) for th in ths]
        t_flood = time.perf_counter() - t0
        assert sum(sent) == 2000
        time.sleep(1.3)                                        # housekeeping flushes the last window
        s = cl.state()
        assert sum(e["action"] == "request refused" for e in s["events"]) <= REFUSALS_SHOWN
        assert any(e["kind"] != "ui" for e in s["events"]), s["events"]        # runner events still visible
        for k in range(MAX_FLIGHT_UI_EVENTS + 100):            # hard cap on what goes into meta.json
            mc._ui_event(-1, "note", f"filler {k}")
        assert cl.call("/api/land", {})[0] == 200
        assert mc.wait_idle(20)
    finally:
        poll.stop()
    res = cl.state()["last_result"]
    assert res["ok"], res
    _, meta = load_flight(res["dir"])
    ev = meta["ui"]["events"]
    refused = [e for e in ev if e["action"] == "request refused"]
    print(f"\nflood: 2000 refused requests in {t_flood:.2f} s -> {len(refused)} ui events; meta ui events {len(ev)}, "
          f"dropped {meta['ui']['events_dropped']}; client connection resets {sum(resets)}; loop during flight: overruns "
          f"{res['overruns']}, lateness {res['lateness_ms']} ms")
    assert _refused_from(refused, "http://evil.example") == 2000                    # nothing lost, just coalesced
    assert len(refused) <= 2 * (t_flood + 3)                   # ~2 per second
    assert len(ev) == MAX_FLIGHT_UI_EVENTS and meta["ui"]["events_dropped"] >= 100
    assert any("more request(s) refused" in e["reason"] and "http://evil.example" in e["reason"] for e in refused)


def test_reset_clears_previous_world_events(srv):
    """R2: after a sim reset the new world's clock restarts at 0; the old world's ui events must not linger."""
    mc, cl, _ = srv
    _ready(mc, cl)
    time.sleep(1.2)                                            # a fresh refusal window
    st, _, _ = raw(httpd_port(cl), "POST", "/api/takeoff", {"Content-Type": "text/plain"}, b"{}")
    assert st == 403
    cl.call("/api/estop", {})
    s = cl.state()
    assert s["t"] > 1.0 and any(e["action"] == "request refused" for e in s["events"])
    assert cl.call("/api/reset", {})[0] == 200
    s = cl.state()
    assert all(e["t"] <= s["t"] + 1e-3 for e in s["events"]), (s["t"], s["events"])
    assert [e["action"] for e in s["events"]] == ["reset"], s["events"]
    _takeoff_to_policy(mc, cl)                                 # the new flight's events show up in order
    s = cl.state()
    acts = [e["action"] for e in s["events"]]
    assert acts[0] == "reset" and "takeoff" in acts and all(e["t"] <= s["t"] + 1e-3 for e in s["events"])
    assert cl.call("/api/land", {})[0] == 200
    assert mc.wait_idle(20)


def test_concurrent_targets_cannot_both_pass_separation(srv2):
    """R4: check + LiveTarget.set are atomic across drones. Two threads send targets 0.5 m apart (each valid alone)
    at the same time, 200 times: at most one may be accepted."""
    mc, cl, _ = srv2
    _ready(mc, cl)
    txy = np.array(cl.call("/api/config")[1]["takeoff_xy_room"])
    poll = Poller(cl, 20.0)
    both = one = none = 0
    try:
        _takeoff_to_policy(mc, cl, poll)
        for trial in range(200):
            est = np.array([d["est"] for d in mc.state("winA")["drones"]])
            for i in (0, 1):                                    # hold where they are (test-only direct write)
                mc._target.set(i, est[i])
            room = est[:, :2] + txy
            mid, u = room.mean(0), (room[1] - room[0]) / np.linalg.norm(room[1] - room[0])
            goal = [mid - 0.25 * u, mid + 0.25 * u]             # 0.5 m apart, each > 0.7 m from the other drone
            xyz = [[float(goal[i][0] - txy[i, 0]), float(goal[i][1] - txy[i, 1]), float(est[i, 2])] for i in (0, 1)]
            bar = threading.Barrier(2)
            ok = [None, None]

            def go(i):
                bar.wait()
                try:
                    mc.set_target(i, xyz[i], client="winA")
                    ok[i] = True
                except Exception as e:
                    ok[i] = False
                    assert "drone" in str(e), e

            ths = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
            [th.start() for th in ths]
            [th.join(5) for th in ths]
            k = sum(ok)
            both += k == 2
            one += k == 1
            none += k == 0
        for i in (0, 1):
            mc._target.set(i, np.array(mc.state("winA")["drones"][i]["est"]))
        assert cl.call("/api/land", {})[0] == 200
        assert mc.wait_idle(20)
    finally:
        poll.stop()
    print(f"\nconcurrent Go x200: both accepted {both}, one {one}, none {none}")
    assert both == 0 and one >= 190
    s = cl.state()
    assert s["last_result"]["ok"], s["last_result"]


# ------------------------------------------------------------------------------------------------ one-click Go
def _until_phase(cl, poll, phases, timeout):
    return _wait(lambda: (lambda s: s if s and s["phase"][0] in phases else None)(poll.last), timeout)


def test_one_click_go_takes_off_flies_and_lands(srv):
    """Go from the ground: take off, fly to the marker, land there once the estimate held within 10 cm for 1 s."""
    mc, cl, _ = srv
    _ready(mc, cl)
    goal = [0.6, -0.4, 0.8]
    poll = Poller(cl)
    try:
        st, r = cl.call("/api/mission", {"drone": 0, "xyz": goal})
        assert st == 200 and r["ok"] and r["took_off"], r
        s = _until_phase(cl, poll, ("policy",), 20)
        assert s is not None and s["mission"]["stage"] in ("takeoff", "fly")
        s = _until_phase(cl, poll, ("hl_land", "landed"), 25)
        assert s is not None, "never landed"
    finally:
        poll.stop()
    assert mc.wait_idle(20)
    s = mc.state()
    assert s["phase"] == ["landed"] and s["last_result"]["ok"] and s["mission"] is None
    reasons = " | ".join(e["reason"] for e in s["events"])
    assert "arrived" in reasons and "did not arrive" not in reasons, reasons
    truth = np.asarray(s["drones"][0]["truth"])
    assert np.linalg.norm(truth[:2] - goal[:2]) < 0.25, truth          # landed under the marker (true position)


def test_one_click_go_bad_marker_never_takes_off(srv):
    mc, cl, _ = srv
    _ready(mc, cl)
    st, r = cl.call("/api/mission", {"drone": 0, "xyz": [0.5, 0.0, 2.6]})       # above the trained z range
    assert st == 400 and r["problems"], r
    time.sleep(0.3)
    s = cl.state()
    assert not s["flying"] and s["mission"] is None and s["can_takeoff"]


def test_one_click_go_in_the_air_and_manual_override(srv):
    """In the air Go lands on arrival; a manual Go / Land cancels the auto-land (the user is in charge)."""
    mc, cl, _ = srv
    _ready(mc, cl)
    poll = Poller(cl)
    try:
        s = _takeoff_to_policy(mc, cl, poll)
        est = s["drones"][0]["est"]
        st, r = cl.call("/api/mission", {"drone": 0, "xyz": [est[0] + 0.4, est[1], 0.6]})
        assert st == 200 and not r["took_off"], r
        assert cl.state()["mission"]["stage"] == "fly"
        st, r = cl.call("/api/target", {"drone": 0, "xyz": [est[0], est[1] + 0.3, 0.6]})    # manual Go
        assert st == 200, r
        assert cl.state()["mission"] is None
        time.sleep(3.0)
        assert poll.last["phase"] == ["policy"]                     # still hovering: no auto-land
        st, r = cl.call("/api/mission", {"drone": 0, "xyz": [est[0] + 0.3, est[1], 0.6]})
        assert st == 200, r
        s = _until_phase(cl, poll, ("hl_land", "landed"), 25)
        assert s is not None
    finally:
        poll.stop()
    assert mc.wait_idle(20) and mc.state()["last_result"]["ok"]


def test_stale_ground_estimate_ignored_between_flights(srv):
    """Between flights the grounded x/y estimate is stale (hand moves since the last reset); Go / Preview from the
    ground are measured from the takeoff point, which the takeoff resets the estimate to."""
    mc, cl, _ = srv
    _ready(mc, cl)
    L = mc.links[0]
    real = L.latest_sample

    def stale():
        s = real()
        if s is None:
            return s
        log = s.log.copy()
        log[0:2] += (3.2, 4.6)                         # what the real drone showed after being carried around
        return type(s)(**{**s.__dict__, "log": log}) if hasattr(s, "__dict__") else s._replace(log=log)
    L.latest_sample = stale
    try:
        assert cl.state()["drones"][0]["est"][0] > 3.0
        st, r = cl.call("/api/predict", {"drone": 0, "xyz": [0.5, 0.0, 0.5], "seconds": 1.0})
        assert st == 200 and r["ok"], r                                   # not "5.3 m from where the drone is"
        st, r = cl.call("/api/mission", {"drone": 0, "xyz": [5.0, 0.0, 0.5]})
        assert st == 400 and not any("max step" in p or "from where" in p for p in r["problems"]), r
    finally:
        L.latest_sample = real


def test_calibrate_checks_and_resets_without_motors(srv):
    """Calibrate: preflight + estimator reset + still/level checks, no motor command; then Go flies as usual."""
    mc, cl, _ = srv
    _ready(mc, cl)
    sent0 = {k: v for k, v in mc.links[0].sent.items()}
    st, r = cl.call("/api/calibrate", {})
    assert st == 200 and r["status"] == "running", r
    assert cl.call("/api/takeoff", {"drones": None})[0] == 409                 # not while calibrating
    s = _wait(lambda: (lambda s: s if s["calibration"]["status"] != "running" else None)(cl.state()), 20)
    assert s is not None, "calibration never finished"
    c = s["calibration"]
    assert c["status"] == "ok" and c["current"], c
    names = {k["name"] for k in c["checks"]}
    assert {"estimator reset", "position reset to 0, 0", "steady", "still", "level", "thrust calibration"} <= names, names
    assert not s["calibrating"] and s["can_takeoff"]
    sent = mc.links[0].sent
    for k in ("setpoint", "hl_takeoff", "hl_land", "stop", "notify"):           # no motor / flight command
        assert sent.get(k, 0) == sent0.get(k, 0), (k, sent0, dict(sent))
    assert sent.get("reset_estimator", 0) == sent0.get("reset_estimator", 0) + 1
    assert any(e["kind"] == "ui" and "READY TO FLY" in e["reason"] for e in s["events"])


def test_hardware_calibrate_after_a_flight_clears_the_off_mark_block():
    """After a flight the drone is carried back to its mark; its old estimate still says it is away (the user saw
    0.97 m), which blocks takeoff. Calibrate must run anyway (it is what fixes it): reset where it stands -> the
    estimate is back at 0, 0 -> takeoff allowed, no tick box needed."""
    from deploy.link import MonotonicClock, Sample
    from deploy.safety import RoomConfig
    from runtime.expert import PositionExpert
    from ui.server import MissionControl

    class FakeLink:
        name, uri, lost = "cf0", "radio://0/80/2M/E7E7E7E701", None

        def __init__(self):
            self.log = np.zeros(13)
            self.log[12] = 4.0
            self.resets = 0

        def latest_sample(self):
            return Sample(self.log.copy(), 0.0, 0.0)

        def drain_samples(self):
            return []

        def connect(self):
            pass

        def preflight(self, expect_firmware="2026.08"):
            return {"ok": True, "checks": [{"name": "battery", "ok": True, "value": 4.0, "msg": "", "severity": "error"}]}

        def reset_estimator(self):
            self.resets += 1
            self.log[0:6] = 0.0
            return True

        def propeller_test(self):
            self.prop_tests = getattr(self, "prop_tests", 0) + 1
            return {"supported": True, "ran": True, "pass_mask": self.mask,
                    "motors_ok": [bool(self.mask >> i & 1) for i in range(4)], "var": {}, "error": None}

        def emergency_stop(self):
            pass

        def close(self):
            pass

    L = FakeLink()
    L.mask = 0b1111
    mc = MissionControl(mode="hardware", n=1, policy=PositionExpert(1), policy_spec="expert", rate_hz=100.0,
                        room=RoomConfig(x=(-2, 2), y=(-2, 2), height=2.5, margin_xy=0.5), takeoff_xy=[[0, 0]],
                        links=[L], clock=MonotonicClock(), runner_kw={"takeoff_height": 0.4}, hover_height=0.4,
                        max_flight_s=60.0, predictor=object(), verbose=False)
    try:
        mc._flights = 1
        L.log[0:2] = [0.596, -0.77]                                         # what the real drone showed
        assert "not on the takeoff mark" in mc._blocked() and "Calibrate" in mc._blocked()
        assert mc.calibrate()["status"] == "running"
        s = _wait(lambda: (lambda s: s if s["calibration"]["status"] != "running" else None)(mc.state()), 10)
        assert s is not None and s["calibration"]["status"] == "ok", s["calibration"]
        assert L.resets == 1 and mc._blocked() is None
        assert not mc.needs_mark_confirm() and s["calibration"]["current"]
        names = [c["name"] for c in s["calibration"]["checks"]]
        assert "position reset to 0, 0" in names and "thrust calibration" in names
        th = [c for c in s["calibration"]["checks"] if c["name"] == "thrust calibration"][0]
        assert "38800" in th["value"]                                       # drone 1's C4 value from drones.json
        mp = [c for c in s["calibration"]["checks"] if c["name"] == "motors and props"][0]
        assert mp["ok"] and mp["value"] == "all 4 pass" and L.prop_tests == 1
        # a bad prop (motor 3 fails) -> not ready, the message names it
        L.mask = 0b1011
        assert mc.calibrate()["status"] == "running"
        s = _wait(lambda: (lambda s: s if s["calibration"]["status"] != "running" else None)(mc.state()), 10)
        assert s["calibration"]["status"] == "failed"
        mp = [c for c in s["calibration"]["checks"] if c["name"] == "motors and props"][0]
        assert not mp["ok"] and "M3" in mp["value"] and "prop" in mp["msg"]
    finally:
        mc.close()
