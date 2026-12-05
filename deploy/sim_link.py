"""cfsim behind the DroneLink protocol: N simulated Crazyflies on one simulated Crazyradio PA.

STABLE API (impl-calib builds on it):

    world = SimWorld(n_drones=2, seed=0, pacing="fast" | "realtime", cmd_hz=100,
                     env_kwargs={"param_overrides": {...}, "extras": ..., "randomize": True, ...},
                     firmware_tag="2026.08", flow_deck=True, estimator=2, controller=1, layout="compact",
                     extra_log_vars=(), same_world=False, spawn_box=1.0, min_spacing=1.0)
    world.links            list[SimLink]  (DroneLink protocol, see link.py)
    world.clock            SimClock: now() = simulated time [s]; sleep_until(t) advances the simulation to t
                           (pacing="realtime": also waits on the wall clock, so the run takes real time)
    world.truth()          dict of (N, ...) arrays: pos, vel, rpy, quat (world frame), takeoff_pos, takeoff_yaw,
                           pos_takeoff (true position in each drone's takeoff frame = what a tape measure gives),
                           est_pos, landed, motors_on, status (cfsim status names), pwm, vbat
    world.takeoff_xy()     (N, 2) takeoff positions in the room frame (what the user measures and configures)
    world.env              the cfsim.CFEnv
    world.faults[i]        fault injection: {"telemetry_loss_after": t, "vbat_bias": dV, "vbat_bias_after": t,
                           "uplink_loss_after": t, "link_dead_after": t (uplink + downlink gone, link.lost set
                           ``lost_delay_s`` (0.4 s) later, like cflib after 100 failed transactions),
                           "backlog_after": t (on-drone TX backlog: packets keep arriving fresh but the sample they
                           carry lags by ``backlog_rate`` (0.3) s per s, up to 2 s = CRTP_TX_QUEUE_SIZE 200),
                           "can_fly_clear_until": t (supervisor not can-fly: HL commands rejected, EBUSY),
                           "drop_takeoffs": k (the next k HL takeoff packets are lost)}   (t = simulated time [s])
    world.packets[i]       every CRTP packet the drone received: (t, port, channel, bytes)
    world.fw[i]            firmware commander state (prio, planner, rpyt_locked, estopped, log of commands)

How it is wired (the same code path as hardware wherever possible):
  * Commands: each SimLink owns cflib's real ``Commander``, ``HighLevelCommander`` and ``Supervisor`` objects
    bound to a fake Crazyflie whose ``send_packet`` captures the CRTP packet. ``SimWorld`` decodes the bytes
    (port 3 RPYT '<fffH', port 7 generic STOP / meta notify-setpoint-stop, port 8 HL TAKEOFF_2/LAND_2/STOP
    '<BBff?f', port 9 supervisor emergency stop) and feeds the env in cflib caller units -- packet layout, float32
    rounding and cflib's pitch negation are exercised. Without cflib a byte-identical local packer is used.
  * Firmware commander emulation (``_FwCommander``, crazyflie-firmware 2026.08): priorities HL 1 < CRTP 2 with
    notify-setpoint-stop relaxing to HL (commander.c L81-98); RPYT thrust lock until a thrust-0 packet
    (crtp_commander_rpyt.c L125-136); HL planner IDLE -> null setpoint = motors off (crtp_commander_high_level.c
    L359-369); takeoff only from IDLE, land from any state but LANDING (planner.c L156/L171); 7th-order
    rest-to-rest trajectory from the current estimate (planner.c L45-57); emergency stop = motors off forever
    (supervisor_state_machine.c L316-333). The on-board position controller of the HL commander is
    ``runtime.expert.PositionExpert`` run on the ON-BOARD estimate (no radio delay on its input).
    APPROXIMATION: its output reaches the cfsim firmware through cfsim's uplink model (~2 ms, 1 % loss); on the
    real drone it is internal.
  * Telemetry: after every env step each new log sample (cfsim's downlink model: latency, loss, 100 Hz) is packed
    by ``logblocks.encode_block`` exactly as log.c would (int16 mm, FP16 single2half, uint16 mV), decoded with
    cflib's ``LogConfig.unpack_log_data`` and pushed into the same ``TelemetryBuffer`` as cflib_link, with a
    24-bit firmware ms timestamp (boot offset per drone) and rx time = cfsim's arrival time.
  * Timing: lock-step. The runner's ``clock.sleep_until(t)`` steps the env up to t; a command sent at time t is
    applied at the start of the next env step (exactly CFEnv's training timing). Real macOS loop jitter is only in
    the wall-clock pacing (``pacing="realtime"``), not in the simulated radio.
  * Separate worlds by default (``same_world=False``: drones_per_world=1, drones_on_dongle=N): CFEnv ends a whole
    world when one of its drones crashes, which would freeze the other drone after a safety stop. Radio sharing
    (drones_on_dongle) is the same either way; shared drafts/downwash need ``same_world=True``.
"""
from __future__ import annotations

import math
import struct
import threading
import time

import numpy as np

from cfsim import CFEnv
from cfsim import state as st
from cfsim.deploy import sim_firmware_for_tag

from .link import Check, LinkBase, precise_sleep_until
from .logblocks import decode_block, encode_block, extra_blocks, layout

try:                                                   # cflib's real packing (optional at import time)
    from cflib.crazyflie.commander import Commander as _CfCommander
    from cflib.crazyflie.high_level_commander import HighLevelCommander as _CfHLC
    from cflib.crazyflie.log import LogConfig as _CfLogConfig
    from cflib.crazyflie.supervisor import Supervisor as _CfSupervisor
    from cflib.crtp.crtpstack import CRTPPacket as _CfPacket
    HAVE_CFLIB = True
except Exception:                                      # pragma: no cover
    HAVE_CFLIB = False

PORT_COMMANDER, PORT_LOCALIZATION, PORT_GENERIC, PORT_HL, PORT_SUPERVISOR, PORT_PLATFORM = 3, 6, 7, 8, 9, 13
HL_STOP, HL_TAKEOFF2, HL_LAND2 = 3, 7, 8
PRIO_HL, PRIO_CRTP = 1, 2
P_IDLE, P_FLYING, P_LANDING = 0, 1, 2

# parameters read_params returns (2026.08 defaults; tests change world.params[i] to emulate overrides)
def _sim_param_defaults():
    from .cflib_link import FLIGHTMODE_DEFAULTS, pid_defaults
    return {**FLIGHTMODE_DEFAULTS, **pid_defaults(), "supervisor.tmblChckEn": 1}


SIM_PARAM_DEFAULTS = _sim_param_defaults()

# sim emulation of extra log variables (value from the cfsim state row at the end of the env step)
_EXTRA_SRC = {"acc.x": (st.ACC_SPEC, 1.0), "acc.y": (st.ACC_SPEC + 1, 1.0), "acc.z": (st.ACC_SPEC + 2, 1.0),
              "stabilizer.thrust": (st.ACT_THRUST, 1.0), "pm.vbat": (st.VTERM, 1.0),
              "motor.m1": (st.PWM, 1.0), "motor.m2": (st.PWM + 1, 1.0), "motor.m3": (st.PWM + 2, 1.0),
              "motor.m4": (st.PWM + 3, 1.0)}


# ------------------------------------------------------------------------------------------------ fake cflib cf
class _Packet:
    """Minimal CRTPPacket (only used without cflib)."""

    def __init__(self, port, channel, data):
        self.port, self.channel, self.data = port, channel, bytes(data)


class _FakePlatform:
    def get_protocol_version(self):
        return 12                                       # crtp.h L33 @ 2026.08


class _FakeCF:
    """Stands in for cflib.crazyflie.Crazyflie: captures every packet cflib's helpers build."""

    def __init__(self, sink):
        self._sink = sink
        self.platform = _FakePlatform()

    def send_packet(self, pk, *a, **k):
        self._sink(pk)

    def add_port_callback(self, port, cb):
        pass

    def remove_port_callback(self, port, cb):
        pass


class _LocalPacker:
    """Byte-identical copies of cflib 0.1.34 packing (commander.py L69-109, high_level_commander.py L83-142,
    supervisor.py L302-320) for environments without cflib."""

    def __init__(self, sink):
        self.sink = sink

    def send_setpoint(self, roll, pitch, yawrate, thrust):
        if thrust > 0xFFFF or thrust < 0:
            raise ValueError("Thrust must be between 0 and 0xFFFF")
        self.sink(_Packet(PORT_COMMANDER, 0, struct.pack("<fffH", roll, -pitch, yawrate, thrust)))

    def send_stop_setpoint(self):
        self.sink(_Packet(PORT_GENERIC, 0, struct.pack("<B", 0)))

    def send_notify_setpoint_stop(self, remain_valid_milliseconds=0):
        self.sink(_Packet(PORT_GENERIC, 1, struct.pack("<BI", 0, remain_valid_milliseconds)))

    def takeoff(self, h, d, group_mask=0, yaw=0.0):
        cur = yaw is None
        self.sink(_Packet(PORT_HL, 0, struct.pack("<BBff?f", HL_TAKEOFF2, group_mask, h, 0.0 if cur else yaw, cur, d)))

    def land(self, h, d, group_mask=0, yaw=0.0):
        cur = yaw is None
        self.sink(_Packet(PORT_HL, 0, struct.pack("<BBff?f", HL_LAND2, group_mask, h, 0.0 if cur else yaw, cur, d)))

    def stop(self, group_mask=0):
        self.sink(_Packet(PORT_HL, 0, struct.pack("<BB", HL_STOP, group_mask)))

    def send_emergency_stop(self):
        self.sink(_Packet(PORT_SUPERVISOR, 1, bytes([3])))


def _poly7(tau):
    """Rest-to-rest 7th-order blend (zero vel/acc/jerk at both ends) used for HL takeoff/land in the sim."""
    t = min(max(tau, 0.0), 1.0)
    return 35 * t ** 4 - 84 * t ** 5 + 70 * t ** 6 - 20 * t ** 7


# ------------------------------------------------------------------------------------------------ firmware side
class _FwCommander:
    """Firmware commander/HL-planner/supervisor state of ONE simulated drone (see module docstring)."""

    def __init__(self):
        self.prio = PRIO_HL
        self.planner = P_IDLE
        self.plan = None                    # (t0, p0 (3,), p1 (3,), duration, yaw_deg)
        self.rpyt_locked = True
        self.estopped = False
        self.pending = None                 # newest RPYT/STOP setpoint received since the last env step
        self.log = []                       # (t, what) for tests
        self.rejected = []

    def rpyt(self, t, roll, pitch, yawrate, thrust):
        if self.estopped:
            return
        self.prio = PRIO_CRTP
        self.planner = P_IDLE               # commander.c L86-88: crtpCommanderHighLevelStop
        if thrust == 0:
            self.rpyt_locked = False
        th = 0 if self.rpyt_locked else thrust
        self.pending = (roll, pitch, yawrate, float(th))

    def stop(self, t):
        if self.estopped:
            return
        self.prio = PRIO_CRTP
        self.planner = P_IDLE
        self.pending = (0.0, 0.0, 0.0, 0.0)
        self.log.append((t, "stop"))

    def notify(self, t):
        self.prio = PRIO_HL
        self.log.append((t, "notify"))

    def hl(self, t, cmd, est13, height=None, duration=None, yaw=None, use_current=True):
        if self.estopped:
            self.rejected.append((t, cmd, "estopped (EBUSY)"))
            return False
        if cmd == HL_STOP:
            self.planner = P_IDLE
            self.log.append((t, "hl_stop"))
            return True
        if cmd == HL_TAKEOFF2 and self.planner != P_IDLE:
            self.rejected.append((t, "takeoff", "planner not idle"))
            return False
        if cmd == HL_LAND2 and self.planner == P_LANDING:
            self.rejected.append((t, "land", "already landing"))
            return False
        if self.planner == P_FLYING and self.plan is not None:
            p0 = self.setpoint(t)                         # from the current HL setpoint
        else:
            p0 = np.asarray(est13[0:3], float).copy()     # IDLE: HL state = estimate (L359-362)
        p1 = np.array([p0[0], p0[1], float(height)])
        yaw_deg = float(est13[8]) if use_current else math.degrees(yaw)
        self.plan = (t, p0, p1, float(duration), yaw_deg)
        self.planner = P_FLYING if cmd == HL_TAKEOFF2 else P_LANDING
        self.log.append((t, "takeoff" if cmd == HL_TAKEOFF2 else "land"))
        return True

    def setpoint(self, t):
        t0, p0, p1, d, _ = self.plan
        return p0 + (p1 - p0) * _poly7((t - t0) / d if d > 0 else 1.0)

    def tick(self, t):
        """Advance the planner; returns 'hl' if the HL commander controls the motors this step."""
        if self.planner == P_LANDING and t >= self.plan[0] + self.plan[3]:
            self.planner = P_IDLE                           # planner.c L114-117 -> null setpoint
        return self.prio == PRIO_HL and self.planner != P_IDLE


# ------------------------------------------------------------------------------------------------ world + clock
class SimClock:
    def __init__(self, world, pacing):
        if pacing not in ("fast", "realtime"):
            raise ValueError("pacing must be 'fast' or 'realtime'")
        self.world = world
        self.realtime = pacing == "realtime"
        self._wall0 = None

    def now(self) -> float:
        return self.world.t

    def sleep_until(self, t: float) -> float:
        w = self.world
        if not self.realtime:
            while w.t + 0.5 * w.dt <= t:
                w.step()
            return 0.0
        if self._wall0 is None:
            self._wall0 = time.perf_counter() - w.t
        while w.t + 0.5 * w.dt <= t:                       # pace every env step on the wall clock
            precise_sleep_until(self._wall0 + w.t)
            w.step()
        return precise_sleep_until(self._wall0 + t)

    def sleep(self, dt):
        return self.sleep_until(self.now() + dt)


class SimWorld:
    def __init__(self, n_drones: int = 2, seed: int = 0, pacing: str = "fast", cmd_hz: int = 100,
                 env_kwargs: dict | None = None, firmware_tag: str = "2026.08", flow_deck: bool = True,
                 estimator: int = 2, controller: int = 1, layout: str = "compact", extra_log_vars=(),
                 same_world: bool = False, spawn_box: float | None = 1.0, min_spacing: float = 1.0,
                 drones_on_dongle: int | None = None, estimator_settle_s: float = 1.0, pm_state: int = 0,
                 supervisor_info: int | None = 0b1111, latency_p95_ms: float | None = 6.0, names=None,
                 boot_ms=None, use_cflib: bool = True):
        self.n = int(n_drones)
        try:
            fw = sim_firmware_for_tag(firmware_tag)
        except ValueError:
            fw = "2026.08"                                   # unknown build: fly it as 2026.08 (preflight fails)
        kw = dict(seed=seed, cmd_hz=cmd_hz, auto_reset=False, max_time_s=1e6, spawn="floor", spawn_yaw=0.0,
                  firmware=fw, drones_per_world=self.n if same_world else 1,
                  drones_on_dongle=drones_on_dongle or max(self.n, 2))
        kw.update(env_kwargs or {})
        self.env = CFEnv(self.n, **kw)
        self.cmd_hz = int(cmd_hz)
        self.dt = 1.0 / cmd_hz
        self._reset_env(spawn_box, min_spacing)
        self.t = 0.0
        self.steps = 0
        self.clock = SimClock(self, pacing)
        self.settings = {"firmware_tag": firmware_tag, "sim_firmware": fw, "flow_deck": flow_deck,
                         "estimator": estimator, "controller": controller, "pm_state": pm_state,
                         "supervisor_info": supervisor_info, "latency_p95_ms": latency_p95_ms,
                         "estimator_settle_s": estimator_settle_s, "layout": layout, "seed": seed,
                         "pacing": pacing, "same_world": same_world, "env_kwargs": {k: v for k, v in kw.items()}}
        self.fw = [_FwCommander() for _ in range(self.n)]
        from runtime.expert import PositionExpert
        self.onboard = PositionExpert(self.n, hz=cmd_hz, firmware=fw, yaw_target=np.zeros(self.n))
        self.faults = [dict() for _ in range(self.n)]
        self.boot_ms = list(boot_ms) if boot_ms is not None else [4321 + 1777 * i for i in range(self.n)]
        self.use_cflib = use_cflib and HAVE_CFLIB
        self._last_obs_t = np.full(self.n, -1.0)
        names = names or [f"sim{i}" for i in range(self.n)]
        self.params = [dict(SIM_PARAM_DEFAULTS) for _ in range(self.n)]   # what read_params returns per drone
        self.lost_delay_s = 0.4
        self.backlog_rate = 0.3
        self._hist = [[] for _ in range(self.n)]             # (t_fw, obs, extra) for the backlog fault
        self._backlog_last = np.full(self.n, -1.0)
        self._lock = threading.RLock()                       # kill-switch threads may send while the loop steps
        self.links = [SimLink(self, i, names[i], layout, extra_log_vars) for i in range(self.n)]
        self.packets = [[] for _ in range(self.n)]           # (t, port, channel, bytes) every captured packet

    def _reset_env(self, spawn_box, min_spacing):
        env = self.env
        for _ in range(5000):
            env.reset()
            xy = env.S[:, st.P0:st.P0 + 2]
            ok = spawn_box is None or np.all(np.abs(xy) <= spawn_box)
            if ok and self.n > 1:
                d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
                ok = d[np.triu_indices(self.n, 1)].min() >= min_spacing
            if ok:
                return
        raise RuntimeError("could not place the sim drones (spawn_box / min_spacing too tight)")

    # ---------------------------------------------------------------------------------------- packets in
    def can_fly(self, i) -> bool:
        base = self.settings["supervisor_info"]
        if base is not None and not (int(base) >> 3) & 1:
            return False
        return not self.t < self.faults[i].get("can_fly_clear_until", -1.0)

    def supervisor_info(self, i):
        """Dynamic supervisor.info bits of drone i (supervisor.c L545-583): the configured base, can_fly (bit 3)
        cleared by the fault, hl_active (bit 8) = planner flying or landing, locked (bit 6) after an e-stop."""
        base = self.settings["supervisor_info"]
        if base is None:
            return None
        v = int(base) & ~((1 << 3) | (1 << 8))
        fc = self.fw[i]
        if self.can_fly(i) and not fc.estopped:
            v |= 1 << 3
        if fc.planner != P_IDLE:
            v |= 1 << 8
        if fc.estopped:
            v |= 1 << 6
        return v

    def _dead(self, i):
        f = self.faults[i]
        return "link_dead_after" in f and self.t >= f["link_dead_after"]

    def _rx(self, i, pk):
        with self._lock:
            self._rx_locked(i, pk)

    def _rx_locked(self, i, pk):
        port = getattr(pk, "port", None)
        ch = getattr(pk, "channel", 0)
        data = bytes(pk.data)
        self.packets[i].append((self.t, port, ch, data))
        f = self.faults[i]
        if "uplink_loss_after" in f and self.t >= f["uplink_loss_after"]:
            return
        if self._dead(i):
            return
        fc = self.fw[i]
        t = self.t
        if port == PORT_COMMANDER and ch == 0:
            roll, pitch_pk, yawrate, thrust = struct.unpack("<fffH", data)
            fc.rpyt(t, roll, -pitch_pk, yawrate, thrust)           # back to cflib caller units
        elif port == PORT_GENERIC and ch == 0:
            if data[0] != 0:
                raise NotImplementedError(f"generic setpoint type {data[0]} not emulated")
            fc.stop(t)
        elif port == PORT_GENERIC and ch == 1:
            assert data[0] == 0 and len(data) == 5, data           # crtp_commander.c L82-103 ASSERT(datalen == 4)
            fc.notify(t)
        elif port == PORT_HL:
            cmd = data[0]
            est = self._onboard13()[i]
            if not self.can_fly(i):                                  # crtp_commander_high_level.c L511-516, L581
                fc.rejected.append((t, cmd, "not can-fly (EBUSY)"))
                return
            if cmd == HL_TAKEOFF2 and f.get("drop_takeoffs", 0) > 0:
                f["drop_takeoffs"] -= 1
                fc.rejected.append((t, cmd, "packet lost (fault)"))
                return
            if cmd in (HL_TAKEOFF2, HL_LAND2):
                _, _, h, yaw, cur, d = struct.unpack("<BBff?f", data)
                if fc.hl(t, cmd, est, h, d, yaw, cur):
                    m = np.zeros(self.n, bool)
                    m[i] = True
                    self.onboard.reset(m)
            elif cmd == HL_STOP:
                fc.hl(t, cmd, est)
            else:
                raise NotImplementedError(f"HL command {cmd} not emulated")
        elif (port == PORT_SUPERVISOR and ch == 1 and data[0] == 3) or (port == PORT_LOCALIZATION and data[:1] == b"\x03"):
            fc.estopped = True
            fc.log.append((t, "estop"))
        elif port == PORT_SUPERVISOR and data[:1] == b"\x04":
            raise NotImplementedError("emergency-stop watchdog not emulated (do not use it)")
        else:
            raise NotImplementedError(f"CRTP port {port} channel {ch} not emulated")

    # ---------------------------------------------------------------------------------------- stepping
    def _onboard13(self) -> np.ndarray:
        """What the on-board controller sees: the estimate (no radio), in log units."""
        S = self.env.S
        o = np.empty((self.n, 13))
        o[:, 0:3] = S[:, st.EST_POS:st.EST_POS + 3]
        o[:, 3:6] = S[:, st.EST_VEL:st.EST_VEL + 3]
        o[:, 6] = np.degrees(S[:, st.EST_RPY])
        o[:, 7] = -np.degrees(S[:, st.EST_RPY + 1])
        o[:, 8] = np.degrees(S[:, st.EST_RPY + 2])
        o[:, 9:12] = S[:, st.GYRO_F:st.GYRO_F + 3]
        o[:, 12] = S[:, st.VTERM]
        return o

    def step(self):
        with self._lock:
            self._step()

    def _step(self):
        n = self.n
        rows = np.full((n, 4), np.nan)
        est = self._onboard13()
        hl = np.zeros(n, bool)
        for i, fc in enumerate(self.fw):
            if fc.estopped:
                rows[i] = 0.0
                continue
            if fc.tick(self.t):
                hl[i] = True
            elif fc.prio == PRIO_HL:                       # planner IDLE at HL priority: null setpoint
                rows[i] = 0.0
            elif fc.pending is not None:
                rows[i] = fc.pending
            fc.pending = None
        if hl.any():
            tgt = np.zeros((n, 3))
            for i in np.flatnonzero(hl):
                tgt[i] = self.fw[i].setpoint(self.t)
                self.onboard.g["yaw_target"][i] = self.fw[i].plan[4]
            a = self.onboard.act(est, tgt)
            rows[hl] = a[hl]
        else:
            self.onboard.act(est, est[:, 0:3])             # keep the on-board PID clock running
        self.env.step(rows)
        self.steps += 1
        self.t = self.steps * self.dt
        self._telemetry()

    def _telemetry(self):
        S = self.env.S
        for i, L in enumerate(self.links):
            f = self.faults[i]
            if self._dead(i):
                if L.lost is None and self.t >= f["link_dead_after"] + self.lost_delay_s:
                    L.lost = (self.t, "Too many packets lost (sim fault link_dead_after)")
                continue
            if self.env.finished[i]:                       # cfsim stopped this drone (crash): it still reports
                obs, t_fw, t_rx = self._onboard13()[i], self.t, self.t
            else:
                if S[i, st.OBS_T] <= self._last_obs_t[i]:
                    continue
                obs = S[i, st.OBS:st.OBS + st.NOBS].copy()
                t_fw, t_rx = float(S[i, st.OBS_T]), float(S[i, st.OBS_RX])
                if self._last_obs_t[i] >= 0:              # CFEnv keeps only the newest packet per env step
                    L.superseded += max(0, int(round((t_fw - self._last_obs_t[i]) / 0.01)) - 1)
            self._last_obs_t[i] = t_fw
            if "telemetry_loss_after" in f and self.t >= f["telemetry_loss_after"]:
                continue
            if "vbat_bias" in f and self.t >= f.get("vbat_bias_after", 0.0):
                obs[12] += f["vbat_bias"]
            extra = {name: float(S[i, src[0]]) * src[1] for name, src in _EXTRA_SRC.items()}
            if "backlog_after" in f:
                H = self._hist[i]
                H.append((t_fw, obs, extra))
                if len(H) > 400:
                    del H[:len(H) - 400]
                if self.t >= f["backlog_after"]:
                    lag = min(2.0, self.backlog_rate * (self.t - f["backlog_after"]))
                    old = [h for h in H if h[0] <= t_fw - lag + 1e-9 and h[0] > self._backlog_last[i]]
                    if not old:
                        continue
                    t_fw, obs, extra = old[-1]
                    t_rx = self.t                                   # arrives "fresh"
                self._backlog_last[i] = t_fw
            ts_ms = (int(round(t_fw * 1000.0)) + self.boot_ms[i]) & 0xFFFFFF
            for b in L.obs_blocks + L.extra_blocks:
                L._deliver(b, ts_ms, encode_block(b, obs, extra), t_rx)

    # ---------------------------------------------------------------------------------------- queries
    def truth(self) -> dict:
        S = self.env.S
        tr = self.env.truth()
        p0 = S[:, st.P0:st.P0 + 3].copy()
        psi0 = S[:, st.PSI0].copy()
        d = tr["pos"] - p0
        c, s = np.cos(psi0), np.sin(psi0)
        pos_to = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])
        status = np.where(S[:, st.STATUS] != 0, S[:, st.STATUS], S[:, st.FW_LOCK]).astype(int)
        return {**tr, "takeoff_pos": p0, "takeoff_yaw": psi0, "pos_takeoff": pos_to,
                "est_pos": S[:, st.EST_POS:st.EST_POS + 3].copy(), "landed": S[:, st.LANDED] > 0.5,
                "pwm": S[:, st.PWM:st.PWM + 4].copy(), "motors_on": S[:, st.PWM:st.PWM + 4].max(1) > 0,
                "status": [st.STATUS_NAMES[k] for k in status], "vbat": S[:, st.VTERM].copy(),
                "estopped": [fc.estopped for fc in self.fw], "finished": self.env.finished.copy()}

    def takeoff_xy(self) -> np.ndarray:
        return self.env.S[:, st.P0:st.P0 + 2].copy()

    def describe(self) -> dict:
        return {**self.settings, "takeoff_xy": self.takeoff_xy().tolist(), "cflib_packing": self.use_cflib,
                "dt": self.dt}


# ------------------------------------------------------------------------------------------------ link
class SimLink(LinkBase):
    def __init__(self, world: SimWorld, i: int, name: str, layout_name: str = "compact", extra_log_vars=()):
        super().__init__(name, f"sim://{i}", world.clock, layout(layout_name), extra_blocks(extra_log_vars))
        self.world = world
        self.i = i
        self.connected = False
        sink = lambda pk: world._rx(i, pk)                  # noqa: E731
        if world.use_cflib:
            fake = _FakeCF(sink)
            self._commander = _CfCommander(fake)
            self._hlc = _CfHLC(fake)
            self._sup = _CfSupervisor(fake)
            self._logconfs = {}
            for b in self.obs_blocks + self.extra_blocks:
                lc = _CfLogConfig(name=b.name, period_in_ms=10)
                for v, f in b.variables:
                    lc.add_variable(v, f)
                lc.data_received_cb.add_callback(self._cflib_cb)
                self._logconfs[b.name] = lc
        else:
            p = _LocalPacker(sink)
            self._commander = self._hlc = self._sup = p
            self._logconfs = None
        self._rx_t = None
        self.superseded = 0     # samples CFEnv delivered within one step and replaced by a newer one (or lost)
        for name, _ in [v for b in self.extra_blocks for v in b.variables]:
            if name not in _EXTRA_SRC:
                raise ValueError(f"sim_link cannot emulate log variable {name!r}; known {sorted(_EXTRA_SRC)}")

    # telemetry in
    def _cflib_cb(self, timestamp, data, logconf):
        self._on_block(logconf.name, timestamp, data, self._rx_t)

    def _deliver(self, block, ts_ms, payload, t_rx):
        if self._logconfs is not None:
            self._rx_t = t_rx
            self._logconfs[block.name].unpack_log_data(payload, ts_ms)    # cflib log.py L334-348
        else:
            self._on_block(block.name, ts_ms, decode_block(block, payload), t_rx)

    # protocol
    def connect(self):
        self.connected = True

    def close(self):
        self.connected = False

    def measure_log_rate(self, duration=1.0):
        """Samples/s incl. the ones CFEnv superseded inside one env step: cfsim's radio model keeps only the newest
        downlink packet per 10 ms step (all the policy needs), so the sim cannot separate radio loss (<= 5 %)
        from superseded samples; on hardware cflib delivers every packet."""
        n0 = self.tel.n_samples + self.superseded
        t0 = self.clock.now()
        self.clock.sleep_until(t0 + duration)
        return (self.tel.n_samples + self.superseded - n0) / max(self.clock.now() - t0, 1e-9)

    def preflight(self, expect_firmware: str = "2026.08", min_vbat_rest: float = 3.8) -> dict:
        from .cflib_link import FLIGHTMODE_DEFAULTS, PID_PARAMS
        from .preflight import evaluate
        s = self.world.settings
        n0 = self.tel.n_samples + self.superseded
        t0 = self.clock.now()
        ages = []
        for k in range(1, 101):                              # 1 s, sample age every 10 ms as the runner sees it
            self.clock.sleep_until(t0 + 0.01 * k)
            a = self.sample_age()
            if math.isfinite(a):
                ages.append(a)
        rate = (self.tel.n_samples + self.superseded - n0) / max(self.clock.now() - t0, 1e-9)
        smp = self.latest_sample()
        p = self.read_params(list(FLIGHTMODE_DEFAULTS) + PID_PARAMS + ["supervisor.tmblChckEn"])
        r = {"firmware_tag": s["firmware_tag"], "firmware_modified": 0,
             "deck_bcFlow2": 1 if s["flow_deck"] else 0,
             "estimator": s["estimator"] if s["flow_deck"] else 1, "controller": s["controller"],
             "pm_state": s["pm_state"], "vbat": None if smp is None else float(smp.log[12]),
             "supervisor_info": self.world.supervisor_info(self.i), "log_rate_hz": rate,
             "latency_p95_ms": s["latency_p95_ms"],
             "flightmode": {k: p[k] for k in FLIGHTMODE_DEFAULTS}, "pid": {k: p[k] for k in PID_PARAMS},
             "tumble_check": p["supervisor.tmblChckEn"],
             "sample_age_ms": ({"p50": float(np.percentile(ages, 50)) * 1e3,
                                "p95": float(np.percentile(ages, 95)) * 1e3} if ages else None)}
        return evaluate(r, expect_firmware, min_vbat_rest=min_vbat_rest, log_hz=100.0)

    def supervisor_info(self):
        v = self.world.supervisor_info(self.i)
        return None if v is None or self.world._dead(self.i) else (v, self.clock.now())

    def reset_estimator(self, timeout: float = 10.0) -> bool:
        """cfsim's estimator frame is the takeoff frame set at reset; emulate the convergence wait only."""
        self.sent.setdefault("reset_estimator", 0)
        self.sent["reset_estimator"] += 1
        self.clock.sleep_until(self.clock.now() + min(self.world.settings["estimator_settle_s"], timeout))
        return True

    def send_setpoint(self, roll, pitch, yawrate, thrust):
        self.sent["setpoint"] += 1
        self._commander.send_setpoint(roll, pitch, yawrate, thrust)

    def send_stop(self):
        self.sent["stop"] += 1
        self._commander.send_stop_setpoint()

    def notify_setpoint_stop(self):
        self.sent["notify"] += 1
        self._commander.send_notify_setpoint_stop()

    def hl_takeoff(self, height_m, duration_s):
        self.sent["hl_takeoff"] += 1
        self._hlc.takeoff(height_m, duration_s, yaw=None)

    def hl_land(self, duration_s, height_m=0.0):
        self.sent["hl_land"] += 1
        self._hlc.land(height_m, duration_s, yaw=None)

    def emergency_stop(self):
        self.sent["estop"] += 1
        self._sup.send_emergency_stop()

    def read_params(self, names) -> dict:
        s = self.world.settings
        known = {"stabilizer.estimator": s["estimator"], "stabilizer.controller": s["controller"],
                 "deck.bcFlow2": int(s["flow_deck"]), "firmware.modified": 0, **self.world.params[self.i]}
        return {k: known.get(k) for k in names}

    def describe(self):
        return {"sim": True, "drone": self.i, **self.world.describe()}


__all__ = ["SimWorld", "SimLink", "SimClock", "HAVE_CFLIB", "SIM_PARAM_DEFAULTS"]
