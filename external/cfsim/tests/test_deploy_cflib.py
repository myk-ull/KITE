"""cflib_link against a fake Crazyflie (no radio): preflight failure modes, log blocks through cflib's LogConfig,
command packets through cflib's Commander / HighLevelCommander / Supervisor, Kalman-reset convergence wait."""
import struct

import numpy as np
import pytest

pytest.importorskip("cflib")

from cflib.crazyflie.commander import Commander                       # noqa: E402
from cflib.crazyflie.high_level_commander import HighLevelCommander   # noqa: E402
from cflib.crazyflie.supervisor import Supervisor                     # noqa: E402
from cflib.utils.callbacks import Caller                              # noqa: E402

from deploy.cflib_link import STATUS_BLOCK, CflibLink                  # noqa: E402
from deploy.logblocks import Block, encode_block                       # noqa: E402
from deploy.preflight import evaluate, format_report                   # noqa: E402

from deploy.cflib_link import FLIGHTMODE_DEFAULTS, pid_defaults        # noqa: E402

GOOD = {"firmware.modified": "0", "deck.bcFlow2": "1", "stabilizer.estimator": "2", "stabilizer.controller": "1",
        "firmware.revision0": "1425219108", "firmware.revision1": "14859", "supervisor.tmblChckEn": "1",
        **{k: str(v) for k, v in FLIGHTMODE_DEFAULTS.items()}, **{k: repr(v) for k, v in pid_defaults().items()}}


class FakeClock:
    """Virtual clock; advancing it makes the fake drone emit its started log blocks."""
    realtime = False

    def __init__(self):
        self.t = 0.0
        self.cfs = []

    def now(self):
        return self.t

    def sleep_until(self, t):
        while self.t + 0.005 <= t:
            self.t = round(self.t + 0.01, 6)
            for cf in self.cfs:
                cf.tick(self.t)
        return 0.0


class FakeLog:
    def __init__(self, cf):
        self.cf = cf

    def add_config(self, lc):
        lc.cf = self.cf
        lc.valid = True
        lc.start = lambda: self.cf.started.append(lc)
        lc.stop = lambda: self.cf.started.remove(lc) if lc in self.cf.started else None
        lc.delete = lambda: None


class FakeParam:
    def __init__(self, cf):
        self.cf = cf

    def get_value(self, name, timeout=60):
        if name not in self.cf.params:
            raise KeyError(name)
        return self.cf.params[name]

    def set_value(self, name, value):
        self.cf.param_writes.append((name, value))


class FakeLinkStats:
    def __init__(self):
        self.latency_updated = Caller()

    def start(self):
        self.latency_updated.call(4.2)

    def stop(self):
        pass


class FakePlatform:
    def get_protocol_version(self):
        return 12


class FakeCF:
    def __init__(self, tag="2026.08", params=None, obs=None, status=(0, 0b1111), kalman_var=0.0005):
        self.tag = tag
        self.params = dict(GOOD if params is None else params)
        self.obs = np.array([0, 0, 0.01, 0, 0, 0, 0.5, -0.3, 10.0, 0.1, -0.2, 0.3, 4.05]) if obs is None else obs
        self.status = status
        self.kalman_var = kalman_var
        self.packets = []
        self.port_cbs = {}
        self.started = []
        self.param_writes = []
        self.platform = FakePlatform()
        self.log = FakeLog(self)
        self.param = FakeParam(self)
        self.link_statistics = FakeLinkStats()
        self.commander = Commander(self)
        self.high_level_commander = HighLevelCommander(self)
        self.supervisor = Supervisor(self)
        self.connection_lost = Caller()
        self.disconnected = Caller()

    def add_port_callback(self, port, cb):
        self.port_cbs.setdefault(port, []).append(cb)

    def remove_port_callback(self, port, cb):
        self.port_cbs.get(port, []).remove(cb)

    def send_packet(self, pk, *a, **k):
        self.packets.append((pk.port, pk.channel, bytes(pk.data)))
        if pk.port == 13 and pk.channel == 1 and bytes(pk.data)[:1] == b"\x01" and self.tag is not None:
            class R:
                channel = 1
                data = bytes([1]) + self.tag.encode() + b"\0"
            for cb in list(self.port_cbs.get(13, [])):
                cb(R())

    def tick(self, t):
        ts = int(round(t * 1000)) + 7000
        for lc in list(self.started):
            b = Block(lc.name, tuple((v.name, _fetch_name(v.fetch_as)) for v in lc.variables))
            extra = {"pm.state": self.status[0], "supervisor.info": self.status[1],
                     "kalman.varPX": self.kalman_var, "kalman.varPY": self.kalman_var, "kalman.varPZ": self.kalman_var}
            if lc.period_in_ms > 10 and int(round(t * 1000)) % lc.period_in_ms:
                continue
            lc.unpack_log_data(encode_block(b, self.obs, extra), ts & 0xFFFFFF)


def _fetch_name(fid):
    from cflib.crazyflie.log import LogTocElement
    return LogTocElement.get_cstring_from_id(fid)


class FakeSCF:
    def __init__(self, cf):
        self.cf = cf

    def open_link(self):
        pass

    def close_link(self):
        pass


def make(clock=None, **kw):
    clock = clock or FakeClock()
    cf = FakeCF(**kw)
    clock.cfs.append(cf)
    return CflibLink("radio://0/80/2M/E7E7E7E701", name="cf0", clock=clock, scf_factory=lambda uri: FakeSCF(cf)), cf


def failed(res):
    return {c["name"] for c in res["checks"] if not c["ok"] and c["severity"] == "error"}


def test_preflight_passes_on_good_drone():
    L, cf = make()
    L.connect()
    res = L.preflight("2026.08")
    assert res["ok"], format_report("cf0", L.uri, res)
    r = res["readings"]
    assert r["firmware_tag"] == "2026.08" and r["log_rate_hz"] == pytest.approx(100, abs=2)
    assert r["vbat"] == pytest.approx(4.05, abs=1e-3) and r["pm_state"] == 0 and r["latency_p95_ms"] == 4.2
    assert {lc.name for lc in cf.started} == {"obs", "status"}
    assert [lc.period_in_ms for lc in cf.started] == [10, 100]


@pytest.mark.parametrize("kw,check", [
    ({"tag": "2025.12"}, "firmware_tag"),            # older release (different thrust map)
    ({"tag": "2026.08 +5"}, "firmware_tag"),         # local build on top of the release
    ({"tag": None}, "firmware_tag"),                 # no reply to the version request
    ({"params": {**GOOD, "deck.bcFlow2": "0"}}, "flow_deck"),
    ({"params": {k: v for k, v in GOOD.items() if k != "deck.bcFlow2"}}, "flow_deck"),   # deck param absent
    ({"params": {**GOOD, "stabilizer.estimator": "1"}}, "estimator"),
    ({"params": {**GOOD, "stabilizer.controller": "2"}}, "controller"),
    ({"status": (1, 0b1111)}, "pm_state"),           # charging on USB
    ({"status": (0, 1 << 6)}, "supervisor"),         # locked (needs reboot)
    ({"status": (0, 1 << 7)}, "supervisor"),         # crashed
    ({"params": {**GOOD, "flightmode.althold": "1"}}, "flightmode"),       # left over from cfclient assisted mode
    ({"params": {**GOOD, "motorPowerSet.enable": "1"}}, "flightmode"),
    ({"params": {**GOOD, "pid_rate.roll_kp": "300.0"}}, "pid_gains"),      # persistent PID override
])
def test_preflight_fails_loudly(kw, check):
    L, cf = make(**kw)
    L.connect()
    res = L.preflight("2026.08")
    assert not res["ok"] and check in failed(res)
    rep = format_report("cf0", L.uri, res)
    assert "FAIL" in rep and check in rep


def test_preflight_low_battery_and_wrong_policy_firmware():
    obs = np.array([0, 0, 0.01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3.6])
    L, _ = make(obs=obs)
    assert "battery" in failed(L.preflight("2026.08"))
    L, _ = make()
    assert "firmware_tag" in failed(L.preflight("2025.12"))       # policy trained for another firmware


def test_evaluate_missing_readings_fail():
    res = evaluate({}, "2026.08")
    assert not res["ok"] and {"firmware_tag", "flow_deck", "estimator", "controller", "battery",
                              "log_rate"} <= failed(res)


def test_telemetry_through_cflib_logconfig_quantised():
    L, cf = make()
    L.connect()
    L.clock.sleep_until(0.2)
    log, t_rx, age = L.latest()
    assert np.allclose(log[0:6], [0, 0, 0.01, 0, 0, 0]) and log[12] == pytest.approx(4.05)
    assert log[8] == pytest.approx(10.0, abs=0.01) and age == 0.0
    s = L.latest_sample()
    assert s.t_fw == pytest.approx(7.2) and s.extra["supervisor.info"] == 0b1111


def test_commands_are_cflib_packets():
    L, cf = make()
    L.connect()
    cf.packets.clear()
    L.send_unlock()
    L.send_setpoint(2.0, 3.0, -10.0, 42000)
    L.notify_setpoint_stop()
    L.hl_takeoff(0.4, 2.0)
    L.hl_land(2.5)
    L.send_stop()
    assert L.flush(1.0)                                                # threaded sender: in order, nothing lost
    L.emergency_stop()
    p = cf.packets
    assert p[0] == (3, 0, struct.pack("<fffH", 0, -0.0, 0, 0))
    assert p[1] == (3, 0, struct.pack("<fffH", 2.0, -3.0, -10.0, 42000))
    assert p[2] == (7, 1, struct.pack("<BI", 0, 0))
    assert p[3][0] == 8 and struct.unpack("<BBff?f", p[3][2])[0] == 7 and struct.unpack("<BBff?f", p[3][2])[4]
    assert p[4][0] == 8 and struct.unpack("<BBff?f", p[4][2])[:3] == (8, 0, 0.0)
    assert p[5] == (7, 0, b"\x00")
    assert p[6] == (9, 1, b"\x03")                                     # supervisor port, CMD_EMERGENCY_STOP
    assert L.sent["setpoint"] == 2 and L.sent["unlock"] == 1 and L.sent["estop"] == 1


def test_reset_estimator_waits_for_variance_convergence():
    L, cf = make()
    L.connect()
    t0 = L.clock.now()
    assert L.reset_estimator(timeout=15.0)
    assert cf.param_writes == [("kalman.resetEstimation", "1"), ("kalman.resetEstimation", "0")]
    assert L.clock.now() - t0 >= 0.1 + 10 * 0.5 - 0.6           # needs 10 samples at 500 ms (cflib method)
    assert {lc.name for lc in cf.started} == {"obs", "status"}  # variance block removed again


def test_reset_estimator_times_out_when_not_converging():
    L, cf = make()
    L.connect()
    k = {"n": 0}
    orig = cf.tick

    def noisy(t):
        k["n"] += 1
        cf.kalman_var = 0.0005 + 0.01 * (k["n"] % 2)
        orig(t)
    cf.tick = noisy
    assert not L.reset_estimator(timeout=3.0)


def test_log_period_must_be_cflib_compatible():
    with pytest.raises(ValueError):
        CflibLink("radio://0/80/2M/E7E7E7E701", log_period_ms=5)
    assert STATUS_BLOCK.size == 3
