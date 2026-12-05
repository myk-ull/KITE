"""deploy/logblocks.py + link.TelemetryBuffer: block sizes, firmware-exact quantisation, cflib decode, merge by
firmware timestamp, timestamp unwrap, packet budget."""
import struct

import numpy as np
import pytest

from deploy import logblocks as lb
from deploy.link import TelemetryBuffer

cflib = pytest.importorskip("cflib")


def _obs(rng):
    return np.array([rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(0, 2.5),
                     rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-1, 1),
                     rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-180, 180),
                     rng.uniform(-400, 400), rng.uniform(-400, 400), rng.uniform(-200, 200), rng.uniform(3.0, 4.2)])


def test_block_sizes_fit_log_max_len():
    (b,) = lb.layout("compact")
    assert b.size == 26 == lb.LOG_MAX_LEN                  # exactly one radio packet per sample
    assert len(b.variables) == 13
    assert [x.size for x in lb.layout("float2")] == [24, 20]
    from cflib.crazyflie.log import LogConfig
    assert LogConfig.MAX_LEN == lb.LOG_MAX_LEN
    ex = lb.extra_blocks([("acc.z", "FP16"), ("stabilizer.thrust", "float")] + [(f"motor.m{i}", "uint16_t")
                                                                              for i in range(1, 5)] * 3)
    assert all(b.size <= 26 for b in ex) and sum(len(b.variables) for b in ex) == 14


def test_single2half_matches_ieee_half_except_ties():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 2000), rng.normal(0, 300, 2000), [0.0, 1.0, -2.5, 65504.0]])
    x32 = x.astype(np.float32)
    ours = np.array([lb.single2half(v) for v in x32], np.uint16)
    ref = x32.astype(np.float16).view(np.uint16)
    # num.c rounds half UP on the mantissa (numpy: half to even); exact ties are the only allowed difference
    tie = (x32.view(np.uint32) & 0x1FFF) == 0x1000
    assert np.array_equal(ours[~tie], ref[~tie])
    assert lb.single2half(np.float32(1e-6)) == 0               # no subnormals in num.c
    assert lb.single2half(np.float32(1e6)) == 0x7C00           # +inf
    assert lb.single2half(float("nan")) == 0x7E00


def test_compact_quantisation_bounds_and_truncation():
    rng = np.random.default_rng(1)
    for _ in range(300):
        o = _obs(rng)
        q = lb.quantise_obs(o, "compact")
        assert np.all(np.abs(q[0:6] - o[0:6]) < 1e-3 + 1e-6)          # 1 mm, 1 mm/s
        assert np.all(np.abs(q[0:6]) <= np.abs(o[0:6]) + 1e-9)         # C cast truncates toward zero
        rel = np.abs(q[6:12] - o[6:12]) / np.maximum(np.abs(o[6:12]), 1e-3)
        assert np.all(rel <= 2 ** -11 + 1e-6)                          # FP16: half an ulp (11 bits)
        assert 0 <= o[12] - q[12] < 1e-3 + 1e-6                        # (uint16_t)(v * 1000)
    # explicit values: stateEstimateZ.x = (int16)(0.0019 * 1000) = 1 -> 0.001 m; -0.0019 -> -1
    o = np.zeros(13)
    o[0], o[1], o[12] = 0.0019, -0.0019, 3.9999
    q = lb.quantise_obs(o)
    assert q[0] == pytest.approx(0.001) and q[1] == pytest.approx(-0.001) and q[12] == pytest.approx(3.999)


def test_float2_layout_is_float32_exact():
    o = _obs(np.random.default_rng(2))
    q = lb.quantise_obs(o, "float2")
    assert np.allclose(q[0:9], o[0:9].astype(np.float32), rtol=0, atol=0)


def test_cflib_unpack_matches_local_decoder():
    from cflib.crazyflie.log import LogConfig
    rng = np.random.default_rng(3)
    for name in ("compact", "float2"):
        for b in lb.layout(name):
            lc = LogConfig(name=b.name, period_in_ms=10)
            for v, f in b.variables:
                lc.add_variable(v, f)
            got = []
            lc.data_received_cb.add_callback(lambda ts, d, c: got.append((ts, d)))
            payload = lb.encode_block(b, _obs(rng))
            lc.unpack_log_data(payload, 12345)
            assert got[0][0] == 12345
            assert got[0][1] == lb.decode_block(b, payload)


def test_merge_two_blocks_by_firmware_timestamp():
    A, B = lb.layout("float2")
    tb = TelemetryBuffer((A, B))
    o = _obs(np.random.default_rng(4))
    tb.push("obsA", 1000, lb.decode_block(A, lb.encode_block(A, o)), t_rx=0.0)
    assert tb.latest() is None                                          # B not seen yet
    tb.push("obsB", 1000, lb.decode_block(B, lb.encode_block(B, o)), t_rx=0.002)
    s = tb.latest()
    assert s.t_fw == pytest.approx(1.0) and s.skew == 0.0 and s.t_rx == 0.002
    assert np.allclose(s.log, lb.quantise_obs(o, "float2"))
    # B of the next sample is lost: A arrives alone -> merged with the old B, skew = one period
    o2 = o + 0.1
    tb.push("obsA", 1010, lb.decode_block(A, lb.encode_block(A, o2)), t_rx=0.012)
    s2 = tb.latest()
    assert s2.skew == pytest.approx(0.010) and s2.t_fw == pytest.approx(1.0)       # oldest part
    assert np.allclose(s2.log[0:6], o2[0:6].astype(np.float32)) and np.allclose(s2.log[6:9], s.log[6:9])
    assert len(tb.drain()) == 2 and tb.drain() == []


def test_extra_block_values_and_offset_estimate():
    (O,) = lb.layout("compact")
    (E,) = lb.extra_blocks([("acc.z", "FP16")])
    tb = TelemetryBuffer((O,), (E,))
    o = _obs(np.random.default_rng(5))
    tb.push(E.name, 500, {"acc.z": 1.0}, 0.0)
    for k, transit in enumerate((0.004, 0.002, 0.006)):
        tb.push(O.name, 500 + 10 * k, lb.decode_block(O, lb.encode_block(O, o)), 10.0 + 0.01 * k + transit)
    s = tb.latest()
    assert s.extra == {"acc.z": 1.0}
    assert tb.offset_min == pytest.approx(10.0 - 0.5 + 0.002)
    # age of the last sample (transit 6 ms) at its rx time = 6 ms - min transit 2 ms
    assert tb.sample_age(s, s.t_rx) == pytest.approx(0.004)


def test_timestamp_unwrap_24bit():
    m = 1 << 24
    assert lb.unwrap_ms(5, None) == 5
    assert lb.unwrap_ms(3, m - 5) == m + 3                            # wrapped forward
    assert lb.unwrap_ms(m - 5, m + 3) == m - 5                        # late packet from before the wrap
    tb = TelemetryBuffer(lb.layout("compact"))
    (O,) = lb.layout("compact")
    vals = lb.decode_block(O, lb.encode_block(O, np.zeros(13)))
    tb.push("obs", m - 10, vals, 0.0)
    tb.push("obs", 0, vals, 0.01)
    assert tb.latest().t_fw == pytest.approx(m * 1e-3)


def test_packet_budget_numbers():
    b = lb.packet_budget(2, 100, 100, 1, radio_tx_per_s=1000, switch_penalty=0.6)
    assert b["uplink_pkt_s"] == 200 and b["downlink_pkt_s"] == 200 and b["min_transactions_s"] == 200
    assert b["utilisation"] == pytest.approx(200 / 600)
    assert b["poll_interval_ms"] == pytest.approx(2 / 600 * 1000)
    b2 = lb.packet_budget(2, 100, 100, 3, radio_tx_per_s=1000, switch_penalty=0.5)    # 13 floats = 3 blocks
    assert b2["utilisation"] > 1.0
    assert lb.packet_budget(2, 50, 100, 1)["min_transactions_s"] == 200               # log rate dominates


def test_cflib_commander_packet_layout():
    """The exact bytes cflib sends (what sim_link decodes)."""
    from cflib.crazyflie.commander import Commander
    from cflib.crazyflie.high_level_commander import HighLevelCommander
    sent = []

    class CF:
        def send_packet(self, pk):
            sent.append((pk.port, pk.channel, bytes(pk.data)))

    c = Commander(CF())
    c.send_setpoint(1.5, 2.5, -30.0, 41000)
    port, ch, data = sent[-1]
    assert (port, ch) == (3, 0) and len(data) == 14
    assert struct.unpack("<fffH", data) == (1.5, -2.5, -30.0, 41000)            # cflib negates pitch
    with pytest.raises(ValueError):
        c.send_setpoint(0, 0, 0, 70000)
    c.send_notify_setpoint_stop()
    assert sent[-1] == (7, 1, struct.pack("<BI", 0, 0))
    c.send_stop_setpoint()
    assert sent[-1] == (7, 0, b"\x00")
    HighLevelCommander(CF()).takeoff(0.4, 2.0, yaw=None)
    assert sent[-1][0] == 8 and struct.unpack("<BBff?f", sent[-1][2]) == (7, 0, pytest.approx(0.4), 0.0, True, 2.0)
