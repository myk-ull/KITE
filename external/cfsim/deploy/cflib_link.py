"""Real Crazyflie behind the DroneLink protocol (cflib 0.1.34, crazyflie-firmware 2026.08).

    from deploy.cflib_link import CflibLink, init_drivers
    init_drivers()
    link = CflibLink("radio://0/80/2M/E7E7E7E701", name="cf0")
    link.connect(); print(link.preflight()); ...; link.close()

Untested on hardware (none attached while this was written); every code path that does not need a radio is
exercised by tests/test_deploy_cflib.py with a fake Crazyflie. What it does, with sources:

  * connect: ``SyncCrazyflie(uri, cf=Crazyflie(rw_cache=...)).open_link()`` (cflib syncCrazyflie.py L69-96: waits
    for the TOCs and parameter values), then starts the telemetry log blocks (logblocks.LAYOUTS, default "compact" =
    ONE 26-byte block at 10 ms) + optional extra blocks at 10 ms + a 100 ms status block (pm.state int8,
    supervisor.info uint16; pm_stm32f4.c L539-547, supervisor.c L709-723). cflib calls our callback on its
    incoming-packet thread with the raw 24-bit ms timestamp (log.py L620-640); ``TelemetryBuffer`` is locked.
  * firmware tag: ``cfsim.deploy.read_firmware_tag`` (CRTP platform port 13, VERSION_GET_FIRMWARE).
  * params: ``cf.param.get_value`` (string) for deck.bcFlow2, stabilizer.estimator/controller, firmware.modified.
  * kalman reset: cflib utils/reset_estimator.py L36-83 (set kalman.resetEstimation 1, 0.1 s, 0; then log
    kalman.varPX/PY/PZ every 500 ms until max-min of the last 10 samples < 0.001 for all three) with a timeout.
    NB varPX/PY/PZ are the body-velocity variances (kalman_core.h L64/L75), which is what the Flow deck observes;
    the x/y POSITION variance grows without bound with a Flow deck, so it cannot be the convergence criterion.
  * latency: cflib link_statistics.Latency pings every 0.1 s on LINKCTRL echo; we time the echoes answered INSIDE
    the measurement window ourselves (cflib's own p95 is over a rolling window that starts at connect and includes
    the TOC/param download burst, link_statistics.py L212-233).
  * commands go through a per-link ``MailboxSender`` thread (link.py): cflib's send_packet blocks for up to the
    0.3-0.55 s it takes to declare a dead link lost (audit/deploy_linkdrop.py); the caller never waits.
    ``emergency_stop`` drops the queue and sends in the CALLING thread (the runner uses one thread per link).
    ``cf.connection_lost`` sets ``link.lost``; the runner lands the other drone on it at once.
  * commands: cf.commander.send_setpoint / send_stop_setpoint / send_notify_setpoint_stop,
    cf.high_level_commander.takeoff/land with yaw=None (useCurrentYaw=True; the default yaw=0.0 would turn the
    drone to yaw 0, high_level_commander.py L83-131), cf.supervisor.send_emergency_stop (port 9, protocol >= 12).
  * all link methods use one shared ``MonotonicClock`` (pass ``clock=``) so the runner compares like with like.
  * Radio: both drones go through ONE Crazyradio PA; cflib multiplexes them on one ``_SharedRadio`` thread
    (crtp/radiodriver.py L79-232). Give the drones different ADDRESSES on the SAME channel and data rate
    (2M), e.g. radio://0/80/2M/E7E7E7E701 and .../E7E7E7E702 (docs/deploy.md runbook).
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from cfsim.deploy import read_firmware_tag

from .link import Check, LinkBase, MailboxSender, MonotonicClock
from .logblocks import Block, extra_blocks, layout

STATUS_BLOCK = Block("status", (("pm.state", "int8_t"), ("supervisor.info", "uint16_t")))

# volatile commander modes (crtp_commander_rpyt.c L71-80 + PARAM_GROUP flightmode L234-274, commander.h L33
# DEFAULT_YAW_MODE XMODE) and the motor override (motors.c L58, PARAM_GROUP motorPowerSet): non-persistent but they
# stay set until reboot, e.g. after flying cfclient's assisted modes. With althold=1 RPYT thrust becomes a vz command.
FLIGHTMODE_DEFAULTS = {"flightmode.althold": 0, "flightmode.poshold": 0, "flightmode.posSet": 0,
                       "flightmode.yawMode": 2, "flightmode.stabModeRoll": 1, "flightmode.stabModePitch": 1,
                       "flightmode.stabModeYaw": 0, "motorPowerSet.enable": 0}
# attitude/rate PID gains (PARAM_PERSISTENT, attitude_pid_controller.c L318-433; defaults platform_defaults_cf2.h =
# cfsim.firmware.DEFAULT_GAINS rows att roll/pitch/yaw, rate roll/pitch/yaw x kp/ki/kd). A persistent (EEPROM) or
# volatile override changes the closed loop the policy was trained on.
PID_PARAMS = [f"pid_{g}.{ax}_{k}" for g in ("attitude", "rate") for ax in ("roll", "pitch", "yaw")
              for k in ("kp", "ki", "kd")]


def pid_defaults() -> dict:
    from cfsim.firmware import DEFAULT_GAINS
    out = {}
    for r, (g, ax) in enumerate([(g, ax) for g in ("attitude", "rate") for ax in ("roll", "pitch", "yaw")]):
        for c, k in enumerate(("kp", "ki", "kd")):
            out[f"pid_{g}.{ax}_{k}"] = float(DEFAULT_GAINS[r, c])
    return out


def init_drivers():
    import cflib.crtp
    cflib.crtp.init_drivers()


class CflibLink(LinkBase):
    def __init__(self, uri: str, name: str | None = None, clock=None, layout_name: str = "compact",
                 extra_log_vars=(), log_period_ms: int = 10, rw_cache: str | None = "./cache",
                 scf_factory=None, threaded_send: bool = True):
        if log_period_ms < 10 or log_period_ms % 10:
            raise ValueError("cflib log periods are multiples of 10 ms (log.py L151)")
        super().__init__(name or uri, uri, clock or MonotonicClock(), layout(layout_name),
                         extra_blocks(extra_log_vars) + (STATUS_BLOCK,))
        self.log_period_ms = int(log_period_ms)
        self.rw_cache = rw_cache
        self._scf_factory = scf_factory
        self.scf = None
        self.cf = None
        self._logconfs = []
        self.link_errors = []
        self._latency_ms = None
        self.threaded_send = threaded_send
        self.estopped = False               # after an emergency stop nothing else is sent (the drone is locked)
        self.dropped_after_estop = 0

    # ------------------------------------------------------------------------------------------------ connect
    def _make_scf(self):
        if self._scf_factory is not None:
            return self._scf_factory(self.uri)
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
        return SyncCrazyflie(self.uri, cf=Crazyflie(rw_cache=self.rw_cache))

    def connect(self):
        if self.scf is not None:
            return
        self.scf = self._make_scf()
        self.scf.open_link()
        self._attach(self.scf.cf)
        self._start_logs()

    def _attach(self, cf):
        """Use an open cflib Crazyflie: link-loss callbacks and the sender thread (no log blocks)."""
        self.cf = cf
        for caller in ("connection_lost", "disconnected"):
            c = getattr(self.cf, caller, None)
            if c is not None:
                c.add_callback(lambda uri, *a, kind=caller: self._on_link_event(kind, a))
        if self.threaded_send and self.sender is None:
            self.sender = MailboxSender(self.name)

    def _on_link_event(self, kind, args):
        t = self.clock.now()
        self.link_errors.append((t, kind, args))
        if kind == "connection_lost" and self.lost is None:
            self.lost = (t, str(args[0]) if args else "connection lost")

    def _start_logs(self):
        from cflib.crazyflie.log import LogConfig
        for b in self.obs_blocks + self.extra_blocks:
            period = 100 if b is STATUS_BLOCK else self.log_period_ms
            lc = LogConfig(name=b.name, period_in_ms=period)
            for v, f in b.variables:
                lc.add_variable(v, f)
            self.cf.log.add_config(lc)                      # raises KeyError if a variable is not in the TOC
            lc.data_received_cb.add_callback(self._cflib_cb)
            lc.start()
            self._logconfs.append(lc)

    def _cflib_cb(self, timestamp, data, logconf):
        self._on_block(logconf.name, timestamp, data)

    def close(self):
        if self.sender is not None:
            self.sender.close(0.5)
            self.sender = None
        for lc in self._logconfs:
            try:
                lc.stop()
                lc.delete()
            except Exception:
                pass
        self._logconfs = []
        try:
            self.cf.link_statistics.stop()
        except Exception:
            pass
        if self.scf is not None:
            self.scf.close_link()
        self.scf = self.cf = None

    # ------------------------------------------------------------------------------------------------ reads
    def _param(self, name):
        try:
            v = self.cf.param.get_value(name, timeout=5)
        except TypeError:
            v = self.cf.param.get_value(name)
        except Exception:
            return None
        try:
            f = float(v)
            return int(f) if f.is_integer() else f
        except (TypeError, ValueError):
            return v

    def read_params(self, names) -> dict:
        return {k: self._param(k) for k in names}

    def measure_log_rate(self, duration=1.0):
        return self.measure_log_rate_and_age(duration)[0]

    def measure_log_rate_and_age(self, duration=1.0, dt=0.01):
        """(samples/s, [sample ages s]) over ``duration``: the age is sampled every ``dt`` exactly as the runner
        sees it (t - t_fw - min transit), with every connected link streaming."""
        n0 = self.tel.n_samples
        t0 = self.clock.now()
        ages = []
        k = 0
        while self.clock.now() < t0 + duration - 1e-9:
            k += 1
            self.clock.sleep_until(min(t0 + k * dt, t0 + duration))
            a = self.sample_age()
            if math.isfinite(a):
                ages.append(a)
        return (self.tel.n_samples - n0) / max(self.clock.now() - t0, 1e-9), ages

    def measure_latency(self, duration=1.0):
        """p95 round-trip latency [ms] of the pings answered INSIDE the window (audit-deploy m4): cflib's own value
        is a rolling p95 since connect, which includes the TOC/param download."""
        import struct as _st
        got, rtt = [], []
        t_wall0 = time.time()

        def echo(pk):
            try:
                hdr, ts = _st.unpack("<Bd", bytes(pk.data)[:9])
            except Exception:
                return
            if hdr == 0 and ts >= t_wall0:
                rtt.append((time.time() - ts) * 1000.0)
        ls = self.cf.link_statistics
        ls.latency_updated.add_callback(got.append)
        port_cb = False
        try:
            self.cf.add_port_callback(15, echo)                 # CRTPPort.LINKCTRL, echo channel 0
            port_cb = True
        except Exception:
            pass
        ls.start()
        try:
            self.clock.sleep_until(self.clock.now() + duration)
        finally:
            ls.stop()
            ls.latency_updated.remove_callback(got.append)
            if port_cb:
                try:
                    self.cf.remove_port_callback(15, echo)
                except Exception:
                    pass
        if rtt:
            self._latency_ms = float(np.percentile(rtt, 95))
            self._latency_src = f"p95 of {len(rtt)} pings in the window"
        else:
            self._latency_ms = float(got[-1]) if got else None
            self._latency_src = "cflib rolling p95 (no echo timed in the window)"
        return self._latency_ms

    def preflight(self, expect_firmware: str = "2026.08", min_vbat_rest: float = 3.8) -> dict:
        from .preflight import evaluate
        self.connect()
        r = {}
        try:
            r["firmware_tag"] = read_firmware_tag(self.cf)
        except Exception as e:
            r["firmware_tag"] = None
            r["firmware_tag_error"] = repr(e)
        p = self.read_params(["firmware.modified", "deck.bcFlow2", "stabilizer.estimator", "stabilizer.controller",
                              "firmware.revision0", "firmware.revision1", "supervisor.tmblChckEn"]
                             + list(FLIGHTMODE_DEFAULTS) + PID_PARAMS)
        r.update({"firmware_modified": p["firmware.modified"], "deck_bcFlow2": p["deck.bcFlow2"],
                  "estimator": p["stabilizer.estimator"], "controller": p["stabilizer.controller"],
                  "firmware_revision": [p["firmware.revision0"], p["firmware.revision1"]],
                  "flightmode": {k: p[k] for k in FLIGHTMODE_DEFAULTS}, "pid": {k: p[k] for k in PID_PARAMS},
                  "tumble_check": p["supervisor.tmblChckEn"]})
        r["log_rate_hz"], ages = self.measure_log_rate_and_age(1.0)
        r["sample_age_ms"] = ({"p50": float(np.percentile(ages, 50)) * 1e3, "p95": float(np.percentile(ages, 95)) * 1e3}
                              if ages else None)
        s = self.latest_sample()
        r["vbat"] = None if s is None else float(s.log[12])
        if s is not None:
            r["pm_state"] = None if "pm.state" not in s.extra else int(s.extra["pm.state"])
            r["supervisor_info"] = None if "supervisor.info" not in s.extra else int(s.extra["supervisor.info"])
        try:
            r["latency_p95_ms"] = self.measure_latency(1.0)
        except Exception as e:
            r["latency_p95_ms"] = None
            r["latency_error"] = repr(e)
        return evaluate(r, expect_firmware, min_vbat_rest=min_vbat_rest, log_hz=1000.0 / self.log_period_ms)

    def propeller_test(self, timeout: float = 10.0) -> dict:
        """The firmware's own propeller test (health.c; cfclient's "Propeller test"): the drone spins each motor in
        turn on the ground and judges the vibration its accelerometer measures. Start: param health.startPropTest = 1;
        done when the log var health.motorTestCount goes up; health.motorPass bit i = motor i+1 passed;
        health.motorVar{X,Y}M1..4 = the measured vibration. MOTORS SPIN (low power, a few seconds): ground only.
        Returns {"supported", "ran", "pass_mask", "motors_ok" [4 bools], "var": {...}, "error"}."""
        from cflib.crazyflie.log import LogConfig
        out = {"supported": False, "ran": False, "pass_mask": None, "motors_ok": None, "var": {}, "error": None}
        if self.estopped:
            out["error"] = "e-stopped: no motor command is sent"
            return out
        try:
            self.cf.param.toc.get_element_by_complete_name("health.startPropTest")
        except Exception:
            el = None
        else:
            el = True
        if not el:
            out["error"] = "this firmware has no health.startPropTest"
            return out
        out["supported"] = True
        names = ["health.motorTestCount", "health.motorPass"]
        types = {"health.motorTestCount": "uint16_t", "health.motorPass": "uint8_t"}
        vals = {}
        lock = threading.Lock()

        def cb(ts, data, lc):
            with lock:
                vals.update(data)
        lc = LogConfig(name="proptest", period_in_ms=100)
        for k in names:
            lc.add_variable(k, types[k])
        # 8 floats = 32 bytes > one log packet (LOG_MAX_LEN 26): one block per axis (4 floats = 16 bytes each)
        var_blocks = []
        for ax in "XY":
            c = LogConfig(name=f"proptest_var{ax}", period_in_ms=200)
            for m in range(1, 5):
                c.add_variable(f"health.motorVar{ax}M{m}", "float")
            var_blocks.append(c)
        started = []
        try:
            for c in (lc, *var_blocks):
                self.cf.log.add_config(c)
                c.data_received_cb.add_callback(cb)
                c.start()
                started.append(c)
            t_end = self.clock.now() + 2.0
            while "health.motorTestCount" not in vals and self.clock.now() < t_end:
                self.clock.sleep_until(self.clock.now() + 0.05)
            if "health.motorTestCount" not in vals:
                out["error"] = "no health log data"
                return out
            n0 = vals["health.motorTestCount"]
            self.cf.param.set_value("health.startPropTest", "1")
            t_end = self.clock.now() + timeout
            while self.clock.now() < t_end:
                with lock:
                    if vals.get("health.motorTestCount", n0) != n0:
                        break
                self.clock.sleep_until(self.clock.now() + 0.05)
            else:
                out["error"] = f"the test did not finish within {timeout:.0f} s"
                return out
            self.clock.sleep_until(self.clock.now() + 0.5)          # the next var / pass packets
            with lock:
                mask = int(vals.get("health.motorPass", 0))
                out["var"] = {k.split(".")[1]: float(v) for k, v in vals.items() if "motorVar" in k}
            out.update(ran=True, pass_mask=mask, motors_ok=[bool(mask >> i & 1) for i in range(4)])
            return out
        except Exception as e:
            out["error"] = repr(e)
            return out
        finally:
            for c in started:
                try:
                    c.stop()
                    c.delete()
                except Exception:
                    pass

    def reset_estimator(self, timeout: float = 15.0, threshold: float = 0.001, window: int = 10) -> bool:
        from cflib.crazyflie.log import LogConfig
        self.cf.param.set_value("kalman.resetEstimation", "1")
        self.clock.sleep_until(self.clock.now() + 0.1)
        self.cf.param.set_value("kalman.resetEstimation", "0")
        hist = {k: [1000.0] * window for k in ("kalman.varPX", "kalman.varPY", "kalman.varPZ")}
        lock = threading.Lock()
        done = threading.Event()

        def cb(ts, data, lc):
            with lock:
                for k in hist:
                    hist[k].append(float(data[k]))
                    hist[k].pop(0)
                if all(max(v) - min(v) < threshold for v in hist.values()):
                    done.set()

        lc = LogConfig(name="kalman_var", period_in_ms=500)
        for k in hist:
            lc.add_variable(k, "float")
        self.cf.log.add_config(lc)
        lc.data_received_cb.add_callback(cb)
        lc.start()
        try:
            t_end = self.clock.now() + timeout
            while not done.is_set() and self.clock.now() < t_end:
                self.clock.sleep_until(self.clock.now() + 0.05)
        finally:
            lc.stop()
            try:
                lc.delete()
            except Exception:
                pass
        return done.is_set()

    # ------------------------------------------------------------------------------------------------ commands
    def _call(self, fn, args):
        cf = self.cf
        if cf is not None:
            fn(cf, *args)

    def _cmd(self, kind, fn, args=(), coalesce=False):
        if self.estopped:
            self.dropped_after_estop += 1
            return
        if self.sender is not None:
            self.sender.put(kind, self._call, fn, args, coalesce=coalesce)
        else:
            self._call(fn, args)

    def send_setpoint(self, roll, pitch, yawrate, thrust):
        self.sent["setpoint"] += 1
        if not 0 <= int(thrust) <= 0xFFFF:                     # cflib raises this in the caller's thread too
            raise ValueError("Thrust must be between 0 and 0xFFFF")
        self._cmd("setpoint", lambda cf, *a: cf.commander.send_setpoint(*a), (roll, pitch, yawrate, thrust),
                  coalesce=True)

    def send_unlock(self):
        """Never coalesced away by a later setpoint (crtp_commander_rpyt.c L125-136 needs this exact packet)."""
        self.sent["unlock"] += 1
        self.sent["setpoint"] += 1
        self._cmd("unlock", lambda cf: cf.commander.send_setpoint(0.0, 0.0, 0.0, 0))

    def send_stop(self):
        self.sent["stop"] += 1
        self._cmd("stop", lambda cf: cf.commander.send_stop_setpoint())

    def notify_setpoint_stop(self):
        self.sent["notify"] += 1
        self._cmd("notify", lambda cf: cf.commander.send_notify_setpoint_stop())

    def hl_takeoff(self, height_m, duration_s):
        self.sent["hl_takeoff"] += 1
        self._cmd("hl_takeoff", lambda cf, h, d: cf.high_level_commander.takeoff(h, d, yaw=None),
                  (height_m, duration_s))

    def hl_land(self, duration_s, height_m=0.0):
        self.sent["hl_land"] += 1
        self._cmd("hl_land", lambda cf, h, d: cf.high_level_commander.land(h, d, yaw=None), (height_m, duration_s))

    def emergency_stop(self):
        """Drop whatever is queued, then send in the CALLING thread (may block on a dead link: call it from one
        thread per link). cflib's Crazyflie._send_lock serialises it with the sender thread."""
        self.sent["estop"] += 1
        self.estopped = True
        if self.sender is not None:
            self.sender.clear()
        cf = self.cf
        if cf is not None:
            cf.supervisor.send_emergency_stop()

    def describe(self):
        return {"sim": False, "uri": self.uri, "log_period_ms": self.log_period_ms,
                "blocks": [[b.name, list(b.variables)] for b in self.obs_blocks + self.extra_blocks],
                "link_errors": [list(map(str, e)) for e in self.link_errors],
                "lost": list(map(str, self.lost)) if self.lost else None,
                "dropped_after_estop": self.dropped_after_estop,
                "sender": self.sender.stats() if self.sender is not None else None,
                "latency_p95_ms": self._latency_ms, "latency_source": getattr(self, "_latency_src", None)}


__all__ = ["CflibLink", "init_drivers", "STATUS_BLOCK", "FLIGHTMODE_DEFAULTS", "PID_PARAMS", "pid_defaults"]
