"""Fixes for docs/audit-deploy.md (2026-12-04): M2 backlog trigger, M3 dry run, M4 policy metadata, m2 HL takeoff
checks, m3 preflight CLI order, m4 latency window, m5 flight-mode/PID params, m6 clean refusals, m7 --room, m8
battery moving mean, m9 stale -> land at once (tested in test_deploy_safety), m10 tilt stage, link loss in sim."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cflib")

from deploy import fly as fly_cli                                     # noqa: E402
from deploy import preflight as preflight_cli                         # noqa: E402
from deploy.runner import (FlightRunner, PreflightError, load_flight, metadata_problems,   # noqa: E402
                           policy_metadata)
from deploy.safety import RoomConfig, SafetyConfig, SafetyMonitor     # noqa: E402
from deploy.sim_link import SimLink, SimWorld                         # noqa: E402
from deploy.targets import TargetSchedule                             # noqa: E402
from runtime.expert import PositionExpert                             # noqa: E402

STUDENT = Path(__file__).resolve().parents[1] / "models" / "fly" / "student.npz"


class Hook(PositionExpert):
    def __init__(self, n, after, fn):
        super().__init__(n)
        self.k, self.after, self.fn = 0, after, fn

    def act(self, log, target):
        self.k += 1
        if self.k == self.after:
            self.fn()
        return super().act(log, target)


def fly(tmp_path, world, policy=None, **kw):
    n = world.n
    kw.setdefault("flight_time_s", 5.0)
    kw.setdefault("takeoff_duration", 1.5)
    kw.setdefault("settle_s", 0.5)
    r = FlightRunner(world.links, policy or PositionExpert(n), kw.pop("targets", TargetSchedule([(0, (0, 0, 0.5))], n)),
                     clock=world.clock, takeoff_xy=world.takeoff_xy(), out_dir=tmp_path, **kw)
    return r, r.run()


def kinds(res, drone=None):
    return [(e["kind"], e["action"]) for e in res.events if e["kind"] != "info" and (drone is None or
                                                                                   e["drone"] == drone)]


# ------------------------------------------------------------------------------------------------ M2 backlog
def test_backlog_is_detected_and_lands(tmp_path):
    """On-drone TX backlog: packets keep arriving (t - t_rx small) but carry ever older samples. The old check
    (receive age only) never fires; the sample-age check lands within backlog_s + ~0.15 s."""
    w = SimWorld(2, seed=3)
    t_f = []
    pol = Hook(2, 150, lambda: (t_f.append(w.t), w.faults[0].update(backlog_after=w.t)))
    r, res = fly(tmp_path, w, policy=pol)
    a, m = load_flight(res.dir)
    assert ("backlog", "land") in kinds(res, 0) and ("peer", "land") in kinds(res, 1)
    assert not any(k == "stale" for k, _ in kinds(res)), "receive age stayed fresh: the stale check cannot see it"
    ev = [e for e in res.events if e["kind"] == "backlog"][0]
    # lag reaches 40 ms after 0.13 s at 0.3 s/s, then 0.2 s debounce
    assert ev["t"] - t_f[0] < 0.04 / w.backlog_rate + r.safety.backlog_s + 0.1
    pre = (a["t"] < t_f[0]) & (a["phase"][:, 0] == 2)
    assert np.nanmax(a["age"][pre | (a["t"] < ev["t"]), 0][-50:]) < 0.03          # receive age fresh
    assert res.final_phase == ["landed", "landed"]


def test_no_backlog_false_alarm_in_nominal_flights(tmp_path):
    for seed in (0, 1, 2):
        w = SimWorld(2, seed=seed)
        r, res = fly(tmp_path / str(seed), w, flight_time_s=6.0)
        assert res.ok, res.events
        sa = res.stats["sample_age_ground_s_policy"]
        assert sa["p100"] < r.safety.max_sample_age_s, sa


# ------------------------------------------------------------------------------------------------ M3 dry run
def test_dry_run_prints_sign_check_state_and_closes(tmp_path, capsys, monkeypatch):
    closed = []
    monkeypatch.setattr(SimLink, "close", lambda self: closed.append(self.name))
    rc = fly_cli.main(["--sim", "--fast", "--dry-run", "--dry-run-s", "1.5", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0 and "ALL CHECKS PASSED" in out
    lines = [ln for ln in out.splitlines() if ln.startswith("sim0 x=")]
    assert len(lines) == 3
    for key in ("x=", "y=", "z=", "vx=", "vy=", "roll=", "pitch=", "yaw=", "vbat=", "age="):
        assert key in lines[0]
    assert sorted(closed) == ["sim0", "sim1"]
    m = json.loads(next(Path(tmp_path).iterdir()).joinpath("meta.json").read_text())
    assert m["dry_run"] and m["kalman_converged"] == [True, True] and m["firmware_expected"] == "2026.08"


def test_dry_run_exit_code_on_kalman_and_geometry(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(SimLink, "reset_estimator", lambda self, timeout=10.0: self.name != "sim1")
    rc = fly_cli.main(["--sim", "--fast", "--dry-run", "--dry-run-s", "0.5", "--out", str(tmp_path / "a")])
    out = capsys.readouterr().out
    assert rc == 1 and "sim1: Kalman reset converged = False" in out and "CHECKS FAILED" in out
    monkeypatch.undo()
    rc = fly_cli.main(["--sim", "--fast", "--dry-run", "--dry-run-s", "0.5", "--out", str(tmp_path / "b"),
                       "--room", "-2", "2", "-2", "2", "2.5", "--takeoff-xy", "0", "-0.6", "0", "0.6"])
    out = capsys.readouterr().out
    assert rc == 1 and "WOULD REFUSE TO FLY: takeoff point" in out


def test_dry_run_restores_the_terminal(tmp_path, monkeypatch):
    """The dry run never creates the keyboard kill switch (no cbreak mode) even without --fast."""
    import deploy.fly as F
    made = []
    monkeypatch.setattr(F, "KeyboardKillSwitch", lambda *a, **k: made.append(1) or F.KillSwitch())
    rc = fly_cli.main(["--sim", "--dry-run", "--dry-run-s", "0.2", "--out", str(tmp_path), "--quiet"])
    assert rc == 0 and not made


# ------------------------------------------------------------------------------------------------ M4 metadata
class NoMeta:
    """A learned-policy stand-in: no metadata, no controller attributes (flies the expert underneath)."""
    metadata = {}

    def __init__(self, n):
        self._p = PositionExpert(n)

    def reset(self, mask=None):
        self._p.reset(mask)

    def act(self, log, target):
        return self._p.act(log, target)


def test_metadata_rules():
    assert metadata_problems({"firmware": "2026.08", "cmd_hz": 100}, 100.0) == []
    assert "50" in metadata_problems({"firmware": "2026.08", "cmd_hz": 100}, 50.0)[0]
    assert metadata_problems({}, 100.0)
    assert metadata_problems({"cmd_hz": 100}, 100.0) == ["policy metadata has no firmware"]
    assert "2025.12" in metadata_problems({"firmware": "2025.12", "cmd_hz": 100}, 100.0, "2026.08")[0]
    md, src = policy_metadata(PositionExpert(2, hz=50))
    assert md["cmd_hz"] == 50 and md["firmware"] == "2026.08"
    assert policy_metadata(NoMeta(2)) == ({}, "missing")


def test_runner_refuses_missing_or_mismatched_metadata(tmp_path):
    w = SimWorld(2, seed=0)
    with pytest.raises(PreflightError, match="allow-metadata-mismatch"):
        fly(tmp_path, w, policy=NoMeta(2))
    assert not any(p[1] in (3, 8) for p in w.packets[0]), "refused before anything was sent"
    _, m = load_flight(next(Path(tmp_path).iterdir()))
    assert m["policy_metadata"]["decision"] == "refuse" and m["aborted"]
    w = SimWorld(2, seed=0)
    r, res = fly(tmp_path / "b", w, policy=NoMeta(2), allow_metadata_mismatch=True)
    assert res.ok and load_flight(res.dir)[1]["policy_metadata"]["decision"].startswith("fly anyway")


def test_rate_mismatch_refused_by_cli(tmp_path, capsys):
    rc = fly_cli.main(["--sim", "--fast", "--quiet", "--rate", "50", "--policy", "expert", "--out", str(tmp_path)])
    assert rc == 0                                         # the expert is built at --rate: consistent
    if STUDENT.exists():
        rc = fly_cli.main(["--sim", "--fast", "--quiet", "--rate", "50", "--policy", str(STUDENT), "--out",
                           str(tmp_path)])
        err = capsys.readouterr().err
        assert rc == 2 and "REFUSING TO FLY" in err and ("50" in err or "metadata" in err)


# ------------------------------------------------------------------------------------------------ m2 takeoff
def test_waits_for_can_fly_before_takeoff(tmp_path):
    w = SimWorld(2, seed=0)
    for i in range(2):
        w.faults[i]["can_fly_clear_until"] = 4.3          # ~0.1 s past the end of preflight + estimator reset
    r, res = fly(tmp_path, w, flight_time_s=2.0)
    assert res.ok, res.events
    t_to = min(t for t, k in w.fw[0].log if k == "takeoff")
    assert t_to >= 4.3 and not w.fw[0].rejected


def test_can_fly_never_set_refuses(tmp_path):
    w = SimWorld(1, seed=0)
    w.faults[0]["can_fly_clear_until"] = 1e9
    with pytest.raises(PreflightError, match="not ready to fly"):
        fly(tmp_path, w)
    assert not any(p[1] in (3, 8) for p in w.packets[0])


def test_lost_takeoff_is_resent(tmp_path):
    w = SimWorld(2, seed=0)
    w.faults[1]["drop_takeoffs"] = 1                       # the first takeoff packet never takes effect
    r, res = fly(tmp_path, w, flight_time_s=2.0)
    assert res.ok, res.events
    resent = [e for e in res.events if e["action"] == "hl_takeoff" and e["drone"] == 1]
    assert len(resent) == 1 and "re-sent" in resent[0]["reason"]
    assert sum(k == "takeoff" for _, k in w.fw[1].log) == 1 and sum(k == "takeoff" for _, k in w.fw[0].log) == 1


def test_takeoff_not_reached_at_handover_lands(tmp_path, monkeypatch):
    w = SimWorld(2, seed=0)
    w.faults[0]["drop_takeoffs"] = 5                       # every takeoff lost; no supervisor info to see it
    monkeypatch.setattr(SimLink, "supervisor_info", lambda self: None)
    r, res = fly(tmp_path, w, flight_time_s=2.0)
    assert ("takeoff", "land") in kinds(res, 0) and ("peer", "land") in kinds(res, 1)
    assert not any(p[1] == 3 and p[0] > 4.0 + 1e-9 and p[3][-2:] != b"\x00\x00" for p in w.packets[0]), \
        "drone 0 never got a policy setpoint"


# ------------------------------------------------------------------------------------------------ link loss (sim)
def test_link_dead_in_sim_lands_peer_and_marks_lost(tmp_path):
    w = SimWorld(2, seed=3)
    t_f = []
    pol = Hook(2, 150, lambda: (t_f.append(w.t), w.faults[0].update(link_dead_after=w.t)))
    r, res = fly(tmp_path, w, policy=pol)
    k1 = kinds(res, 1)
    assert ("peer", "land") in k1 and res.final_phase == ["lost", "landed"]
    ev = [e for e in res.events if e["kind"] == "link_lost"][0]
    assert ev["t"] - t_f[0] == pytest.approx(w.lost_delay_s, abs=0.02)


def test_connection_lost_lands_peer_immediately(tmp_path):
    """cflib's connection_lost (link.lost) with telemetry still fresh: the peer gets its land command that tick."""
    w = SimWorld(2, seed=3)
    t_f = []
    pol = Hook(2, 150, lambda: (t_f.append(w.t), setattr(w.links[0], "lost", (w.t, "test"))))
    r, res = fly(tmp_path, w, policy=pol)
    t_land = min(t for t, k in w.fw[1].log if k == "land")
    assert t_land - t_f[0] <= 0.011 and res.final_phase[0] == "lost"


# ------------------------------------------------------------------------------------------------ m10 tilt stage
def test_tilt_warn_stage_lands(tmp_path):
    class Tilt(PositionExpert):
        k = 0

        def act(self, log, target):
            a = super().act(log, target)
            Tilt.k += 1
            if Tilt.k > 60:
                a[0, 0] = 40.0                              # hold 40 deg roll: above 35, below the 45 deg cut
            return a
    w = SimWorld(2, seed=3)
    r, res = fly(tmp_path, w, policy=Tilt(2))
    k0 = kinds(res, 0)
    assert k0[0] == ("tilt_warn", "land"), k0
    a, _ = load_flight(res.dir)
    tl = np.degrees(np.arccos(np.cos(np.radians(a["log"][:, 0, 6])) * np.cos(np.radians(a["log"][:, 0, 7]))))
    ev = [e for e in res.events if e["kind"] == "tilt_warn"][0]
    first = a["t"][np.flatnonzero(tl > 35)[0]]
    assert ev["t"] - first == pytest.approx(0.1, abs=0.015)
    assert res.final_phase[1] == "landed"


def test_tilt_warn_monitor_debounce():
    lo, hi = RoomConfig().fence_for([[0, 0]])
    mon = SafetyMonitor(SafetyConfig(fence_lo=lo, fence_hi=hi), 1)
    lg = np.array([[0, 0, 0.5, 0, 0, 0, 38.0, 0, 0, 0, 0, 0, 3.9]])
    one = np.ones(1, bool)
    assert mon.check(0.0, lg, np.zeros(1), one, np.zeros(1), one) == []
    assert mon.check(0.05, lg, np.zeros(1), one, np.zeros(1), one) == []
    out = mon.check(0.10, lg, np.zeros(1), one, np.zeros(1), one)
    assert [(t.kind, t.action) for t in out] == [("tilt_warn", "land")]


# ------------------------------------------------------------------------------------------------ m8 battery
def test_battery_moving_mean_is_not_reset_by_noise():
    """vbat alternating 3.10 / 3.22 V (mean 3.16): the old per-sample debounce reset on every 3.22 sample and
    never landed; the 1 s moving mean lands after 1 s. A mean of 3.25 V with dips to 3.15 V does not land."""
    lo, hi = RoomConfig().fence_for([[0, 0]])
    for vals, expect in (((3.10, 3.22), True), ((3.15, 3.35), False)):
        mon = SafetyMonitor(SafetyConfig(fence_lo=lo, fence_hi=hi), 1)
        fired = None
        for k in range(300):
            t = 2.0 + 0.01 * k
            lg = np.array([[0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, vals[k % 2]]])
            out = mon.check(t, lg, np.zeros(1), np.ones(1, bool), np.array([t]), np.ones(1, bool))
            if out and fired is None:
                fired = t
        assert (fired is not None) == expect
        if expect:
            assert fired == pytest.approx(3.0, abs=0.011)


# ------------------------------------------------------------------------------------------------ m3/m5 preflight
def test_preflight_cli_connects_all_before_measuring(monkeypatch, capsys):
    order = []
    orig_c, orig_p = SimLink.connect, SimLink.preflight
    monkeypatch.setattr(SimLink, "connect", lambda self: (order.append(("connect", self.name)), orig_c(self))[1])
    monkeypatch.setattr(SimLink, "preflight", lambda self, **kw: (order.append(("preflight", self.name)),
                                                                  orig_p(self, **kw))[1])
    assert preflight_cli.main(["--sim"]) == 0
    assert [o[0] for o in order] == ["connect", "connect", "preflight", "preflight"]
    out = capsys.readouterr().out
    assert "sample_age" in out and "flightmode" in out and "pid_gains" in out


@pytest.mark.parametrize("param,val,check", [("flightmode.althold", 1, "flightmode"),
                                             ("motorPowerSet.enable", 2, "flightmode"),
                                             ("pid_attitude.pitch_kp", 7.0, "pid_gains")])
def test_preflight_refuses_non_default_modes_and_gains(tmp_path, param, val, check):
    w = SimWorld(1, seed=0)
    w.params[0][param] = val
    with pytest.raises(PreflightError, match=check):
        fly(tmp_path, w)
    assert not any(p[1] in (3, 8) for p in w.packets[0])


# ------------------------------------------------------------------------------------------------ m4 latency
def test_latency_uses_only_pings_in_the_window():
    """cflib's latency_updated reports a rolling p95 since connect (here a stale 40 ms from the TOC download);
    the link times the echoes of the pings sent inside the window itself."""
    import struct
    import time as _t
    from cflib.utils.callbacks import Caller
    from deploy.cflib_link import CflibLink

    class LS:
        def __init__(self, cf):
            self.cf, self.latency_updated = cf, Caller()

        def start(self):
            for _ in range(5):
                ts = _t.time()
                _t.sleep(0.003)                             # 3 ms round trip

                class P:
                    data = struct.pack("<Bd", 0, ts)
                for cb in list(self.cf.cbs.get(15, [])):
                    cb(P())
                self.latency_updated.call(40.0)             # cflib's rolling p95 incl. the connect burst

        def stop(self):
            pass

    class CF:
        def __init__(self):
            self.cbs = {}
            self.link_statistics = LS(self)

        def add_port_callback(self, port, cb):
            self.cbs.setdefault(port, []).append(cb)

        def remove_port_callback(self, port, cb):
            self.cbs[port].remove(cb)
    L = CflibLink("radio://0/80/2M/E7E7E7E701", threaded_send=False)
    L.cf = CF()
    lat = L.measure_latency(0.01)
    assert 2.5 < lat < 10.0 and "window" in L._latency_src


# ------------------------------------------------------------------------------------------------ m6/m7 CLI
@pytest.mark.parametrize("argv,msg", [
    (["--uris", "foo", "--room", "-2", "2", "-2", "2", "2.5", "--takeoff-xy", "0", "0", "--margin", "0.5"],
     "not a Crazyradio URI"),
    (["--sim", "--fast", "--policy", "models/fly/nope.npz"], "no such file"),
    (["--sim", "--fast", "--targets", "nope.json"], "neither a preset"),
])
def test_cli_refuses_cleanly(argv, msg, tmp_path, capsys):
    rc = fly_cli.main(argv + ["--quiet", "--out", str(tmp_path), "--no-keyboard"])
    err = capsys.readouterr().err
    assert rc == 2 and "REFUSING TO FLY" in err and msg in err, err


def test_room_required_on_hardware():
    with pytest.raises(SystemExit, match="--room"):
        fly_cli.main(["--uris", "radio://0/80/2M/E7E7E7E701", "--takeoff-xy", "0", "0"])


def test_sample_age_ground_logged(tmp_path):
    w = SimWorld(2, seed=1)
    r, res = fly(tmp_path, w, flight_time_s=2.0)
    a, m = load_flight(res.dir)
    assert a["sample_age_ground"].shape == a["sample_age"].shape and all(math.isfinite(x) for x in m["offset_ground_s"])
    pol = a["phase"] == 2
    assert np.nanmedian(a["sample_age_ground"][pol]) == pytest.approx(np.nanmedian(a["sample_age"][pol]), abs=0.003)
