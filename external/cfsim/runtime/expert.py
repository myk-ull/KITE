"""Classic expert: port of the Crazyflie firmware PID position controller, run on the LAPTOP (numpy only).

Source: bitcraze/crazyflie-firmware tag **2026.08** (fetched with ``gh api repos/bitcraze/crazyflie-firmware/contents/
...?ref=2026.08``):
  * src/modules/src/controller/position_controller_pid.c  (``positionController`` L193-234,
    ``velocityController`` L236-267, ``positionControllerResetAllPID`` L269-277, limits L60-70)
  * src/utils/src/pid.c ``pidUpdate`` L58-145 (D on measurement, optional lpf2p on D, integral clamp, FF on desired,
    output clamp), ``pidReset`` L151-157; src/utils/interface/pid.h L33-34 (DEFAULT_PID_INTEGRATION_LIMIT 5000,
    output limit 0 = none)
  * src/utils/src/filter.c ``lpf2pSetCutoffFreq`` / ``lpf2pApply`` L74-101 (D-term filter, 20 Hz at 100 Hz)
  * src/platform/interface/platform_defaults_cf2.h L132-175 (gains, limits, thrust base/min) and
    platform_defaults.h L122-147 (D filter enable/cutoff); stabilizer_types.h L373 POSITION_RATE = 100 Hz
  * CONFIG_CONTROLLER_PID_FILTER_ALL / _IMPROVED_BARO_Z_HOLD are off by default (src/modules/src/Kconfig L18-28),
    so the plain gains (not the *_BARO_Z_HOLD ones) and thrustBase 36000 apply.

Cascade (per axis, every 1/hz s, on the cflib STATE ESTIMATE the laptop receives):
  position PID (body-yaw frame for x/y) -> velocity setpoint, |v_xy| <= 1.0*1.1, |v_z| <= max(1.0, 0.5)*1.1 m/s
  velocity PID -> pitch = -PID(vx_body), roll = -PID(vy_body) (output limit 20*1.1, then constrained to 20 deg),
  thrust = PID(vz)*1000 + thrustBase (36000), >= thrustMin (20000), <= 65535 (PID output limit 65535/2/1000).

Thrust units. Inside the firmware the position controller writes ``actuatorThrust`` (controller_pid.c L115-117),
exactly the variable the legacy RPYT path fills from ``setpoint->thrust`` (L121-123), so the controller's thrust is
the SAME u16 as the cflib send_setpoint thrust for the same firmware: no rescaling. On 2026.08 (battery-compensated
2.1+ map, THRUST_MAX 0.12 N/motor) hover of the 30.6 g Flow-deck drone is ~41 000 (cfsim/firmware.py), i.e. above
thrustBase 36000; in the firmware (and here) the z velocity-PID integrator (ki 15) supplies the ~5000 difference
(integ ~0.33). The only version-dependent step is the RPYT commander's cap on the release (60000, applied here so
the commanded value equals what the firmware will use; ``FIRMWARE_RPYT``).

Laptop additions (not in the firmware position controller): yaw is held with a P loop on the estimated yaw,
yawrate = yaw_kp * error (deg/s, |.| <= yawrate_max) sent as a cflib yawrate (+ = clockwise, so sign flipped).

Sign conventions of the output (cflib ``send_setpoint`` caller arguments, see cfsim/env.py):
  firmware attitude.pitch is in the legacy frame (= -theta); cflib negates pitch once when packing, and the firmware
  uses packet pitch as the legacy setpoint, so cflib pitch = -attitude.pitch = +PID(vx_body) (+ = nose down,
  forward). cflib roll = attitude.roll = -PID(vy_body) (+ = right side down -> -y).
"""
from __future__ import annotations

import math

import numpy as np

# crtp_commander_rpyt.c legacy decode per firmware (MIN_THRUST, cap); mirrors cfsim.firmware.FIRMWARE_VERSIONS
FIRMWARE_RPYT = {"2026.08": (1000.0, 60000.0), "master": (7000.0, 65535.0), "2025.12": (1000.0, 60000.0)}
FIRMWARE_ALIASES = {"2025.12.1": "2026.08", "2026.04": "2026.08"}

# platform_defaults_cf2.h @ 2026.08 (L132-175) + pid.h + platform_defaults.h: the firmware's own values
FIRMWARE_GAINS = dict(
    pos_kp=(2.0, 2.0, 2.0), pos_ki=(0.0, 0.0, 0.5), pos_kd=(0.0, 0.0, 0.0), pos_kff=(0.0, 0.0, 0.0),
    vel_kp=(25.0, 25.0, 25.0), vel_ki=(1.0, 1.0, 15.0), vel_kd=(0.0, 0.0, 0.0), vel_kff=(0.0, 0.0, 0.0),
    xy_vel_max=1.0, z_vel_max=1.0, vel_max_overhead=1.10,        # PID_POS_VEL_{X,Y,Z}_MAX, velMaxOverhead
    rp_limit=20.0, rp_limit_overhead=1.10,                       # PID_VEL_{ROLL,PITCH}_MAX, rpLimitOverhead
    thrust_base=36000.0, thrust_min=20000.0, thrust_scale=1000.0,  # PID_VEL_THRUST_BASE / _MIN, thrustScale
    i_limit=5000.0,                                              # DEFAULT_PID_INTEGRATION_LIMIT (all 6 PIDs)
    pos_i_limit=None, vel_i_limit=None,                          # per-axis override (pidSetIntegralLimit), 3-tuples
    d_filter=True, d_cutoff=20.0,                                # PID_{POS,VEL}_{XY,Z}_FILT_ENABLE / _CUTOFF
    yaw_kp=3.0, yawrate_max=90.0, yaw_target=0.0,               # laptop yaw hold (not firmware)
    takeoff_z=None,                                              # laptop takeoff guard [m] (None = off), see act()
    ff_after_clamp=False,    # TrackingExpert only: clamp the PID part to the limit above, THEN add the marker velocity
    ff_vel_max=2.0,          # ... and clamp the sum to ff_vel_max * vel_max_overhead (MLP 2.5: markers up to 1 m/s)
)

# Expert defaults = firmware values + three documented changes (plan-mlp.md "Findings - impl-pipeline", expert gate).
# The firmware loop is tuned for the high-level commander's smooth trajectories; with STEP targets (this task) the
# z integrators wind up (pos-z ki 0.5 and vz ki 15 with the 5000 default iLimit, plus the vz integrator having to
# carry thrust from base 36000 up to the ~41000 hover of the 2026.08 thrust map): 0.1-0.4 m z overshoot that takes
# > 4 s to decay. Measured in cfsim with a perfect estimator (other extras on, 512 episodes): firmware values 78 %
# success; with the changes below 100 %, median hold RMS 0.021 m.
#   thrust_base 41000: hover thrust of the 30.6 g drone on 2026.08 (cfsim/firmware.py hover_thrust_u16 = 40 985;
#     position_controller_pid.c L56 documents thrustBase as "approximate throttle needed when in perfect hover").
#   pos_i_limit z 0.2 m*s (pos-z integral contributes <= 0.1 m/s), vel_i_limit z 0.5 m (<= 7500 thrust units,
#     covers the mass / battery spread of the randomisation): the firmware's pidSetIntegralLimit, runtime tunable.
#   takeoff guard (see act()).
DEFAULT_GAINS = {**FIRMWARE_GAINS, "thrust_base": 41000.0, "pos_i_limit": (5000.0, 5000.0, 0.2),
                 "vel_i_limit": (5000.0, 5000.0, 0.5), "takeoff_z": 0.15}


def _lpf2p_coeffs(fs: float, fc: float):
    """filter.c lpf2pSetCutoffFreq."""
    fr = fs / fc
    ohm = math.tan(math.pi / fr)
    c = 1.0 + 2.0 * math.cos(math.pi / 4.0) * ohm + ohm * ohm
    b0 = ohm * ohm / c
    return (b0, 2.0 * b0, b0, 2.0 * (ohm * ohm - 1.0) / c,
            (1.0 - 2.0 * math.cos(math.pi / 4.0) * ohm + ohm * ohm) / c)


def _wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


class _PID:
    """Batched pid.c: 3 axes per drone (x, y, z) in (N, 3) arrays."""

    def __init__(self, n, kp, ki, kd, kff, dt, i_limit, d_filter, fs, fc):
        self.kp, self.ki, self.kd, self.kff = (np.asarray(v, float) for v in (kp, ki, kd, kff))
        self.dt = dt
        self.i_limit = np.asarray(i_limit, float)
        self.d_filter = d_filter
        self.c = _lpf2p_coeffs(fs, fc)
        self.integ = np.zeros((n, 3))
        self.prev = np.zeros((n, 3))
        self.d1 = np.zeros((n, 3))
        self.d2 = np.zeros((n, 3))

    def reset(self, m, actual):
        """pidReset: error, integ, deriv = 0, prevMeasured = actual (D-filter delay elements are not reset)."""
        self.integ[m] = 0.0
        self.prev[m] = actual

    def update(self, desired, measured, out_limit):
        """pidUpdate for the 3 axes; desired/measured (N, 3), out_limit (3,) (0 = none). Returns (N, 3)."""
        err = desired - measured
        out = self.kp * err
        deriv = -(measured - self.prev) / self.dt
        if self.d_filter:
            b0, b1, b2, a1, a2 = self.c
            d0 = deriv - self.d1 * a1 - self.d2 * a2
            d0 = np.where(np.isfinite(d0), d0, deriv)
            deriv = d0 * b0 + self.d1 * b1 + self.d2 * b2
            self.d2 = self.d1
            self.d1 = d0
        deriv = np.where(np.isnan(deriv), 0.0, deriv)
        out = out + self.kd * deriv
        self.integ = self.integ + err * self.dt
        il = self.i_limit                                     # per axis; 0 = no clamp (pid.c L111-114)
        self.integ = np.where(il != 0, np.clip(self.integ, -il, il), self.integ)
        out = out + self.ki * self.integ + self.kff * desired
        lim = np.asarray(out_limit, float)
        out = np.where(lim > 0, np.clip(out, -lim, lim), out)
        self.prev = np.array(measured, float, copy=True)
        return out


class PositionExpert:
    """Firmware PID position controller on the laptop: ``act(log (N, 13), target (N, 3)) -> (N, 4)`` cflib
    send_setpoint values (roll deg, pitch deg, yawrate deg/s, thrust u16). ``reset(mask)`` at every episode start
    (the firmware resets all position PIDs when the commander switches into position mode)."""

    def __init__(self, n: int, hz: float = 100.0, firmware: str = "2026.08", **gains):
        bad = set(gains) - set(DEFAULT_GAINS)
        if bad:
            raise ValueError(f"unknown gains {sorted(bad)}; valid: {sorted(DEFAULT_GAINS)}")
        self.g = {**DEFAULT_GAINS, **gains}
        fw = FIRMWARE_ALIASES.get(firmware, firmware)
        if fw not in FIRMWARE_RPYT:
            raise ValueError(f"unknown firmware {firmware!r}; known {sorted(FIRMWARE_RPYT)}")
        self.firmware = fw
        self.min_thrust, self.max_thrust = FIRMWARE_RPYT[fw]
        self.n = int(n)
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        g = self.g
        il_p = np.full(3, g["i_limit"]) if g["pos_i_limit"] is None else np.asarray(g["pos_i_limit"], float)
        il_v = np.full(3, g["i_limit"]) if g["vel_i_limit"] is None else np.asarray(g["vel_i_limit"], float)
        self.pid_pos = _PID(self.n, g["pos_kp"], g["pos_ki"], g["pos_kd"], g["pos_kff"], self.dt, il_p,
                            g["d_filter"], self.hz, g["d_cutoff"])
        self.pid_vel = _PID(self.n, g["vel_kp"], g["vel_ki"], g["vel_kd"], g["vel_kff"], self.dt, il_v,
                            g["d_filter"], self.hz, g["d_cutoff"])
        ov = g["vel_max_overhead"]
        # positionController L196-200 / velocityController L239-242
        self.lim_pos = np.array([g["xy_vel_max"] * ov, g["xy_vel_max"] * ov, max(g["z_vel_max"], 0.5) * ov])
        self.lim_vel = np.array([g["rp_limit"] * g["rp_limit_overhead"], g["rp_limit"] * g["rp_limit_overhead"],
                                 (65535 // 2) / g["thrust_scale"]])
        self._fresh = np.ones(self.n, bool)
        self.vel_sp = np.zeros((self.n, 3))     # last velocity setpoint (body-yaw x/y, world z) for debugging
        # shared policy-metadata interface (plan-fixes.md): what the deploy runner checks against the link
        self.metadata = {"policy": "expert", "firmware": self.firmware, "cmd_hz": int(round(self.hz)),
                         "gains": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.g.items()}}

    def reset(self, mask=None):
        m = np.ones(self.n, bool) if mask is None else np.asarray(mask)
        if m.dtype != bool:
            mm = np.zeros(self.n, bool)
            mm[m] = True
            m = mm
        self._fresh[m] = True
        for p in (self.pid_pos, self.pid_vel):
            p.integ[m] = 0.0
            p.d1[m] = 0.0
            p.d2[m] = 0.0

    def act(self, log, target) -> np.ndarray:
        log = np.asarray(log, float)
        target = np.asarray(target, float)
        if target.shape[-1] == 6:       # (N, 6) [pos, vel] target (plan-track.md): this controller ignores the velocity
            target = target[..., :3]
        target = np.broadcast_to(target, (self.n, 3))
        g = self.g
        yaw = np.radians(log[:, 8])
        c, s = np.cos(yaw), np.sin(yaw)
        px, py, pz = log[:, 0], log[:, 1], log[:, 2]
        vx, vy, vz = log[:, 3], log[:, 4], log[:, 5]
        pos_b = np.column_stack([px * c + py * s, -px * s + py * c, pz])       # state_body_x/y (L208-209), z
        vel_b = np.column_stack([vx * c + vy * s, -vx * s + vy * c, vz])       # state_body_vx/vy (L247-248), vz
        if self._fresh.any():           # positionControllerResetAllPID(x, y, z) L269-277: prev = actual, 0 for vel
            f = self._fresh
            self.pid_pos.reset(f, pos_b[f])
            self.pid_vel.reset(f, 0.0)
            self._fresh[:] = False
        tx, ty, tz = target[:, 0], target[:, 1], target[:, 2]
        # Takeoff guard (laptop addition, stateless): below takeoff_z the xy setpoint is the current xy estimate,
        # i.e. a vertical takeoff like the firmware's high-level-commander takeoff (planner.c plans a trajectory
        # from the current x, y straight up). Without it the full xy position error commands up to 20 deg of tilt
        # while the drone still sits on the floor / in ground effect; the firmware attitude + rate integrators
        # wind up against the floor and the drone flips on lift-off (20 % floor crashes in cfsim, extras="none").
        low = pz < (self.g["takeoff_z"] if self.g["takeoff_z"] is not None else -np.inf)
        if low.any():
            tx = np.where(low, px, tx)
            ty = np.where(low, py, ty)
        des = np.column_stack([tx * c + ty * s, -tx * s + ty * c, tz])          # setp_body_x/y (L205-206), z
        out_pos = self.pid_pos.update(des, pos_b, self.lim_pos)                # L219-231 (mode.x/y/z = modeAbs)
        out_vel = self.pid_vel.update(out_pos, vel_b, self.lim_vel)            # L251-258
        self.vel_sp = out_pos
        att_pitch = np.clip(-out_vel[:, 0], -g["rp_limit"], g["rp_limit"])     # legacy frame (-theta)
        att_roll = np.clip(-out_vel[:, 1], -g["rp_limit"], g["rp_limit"])
        thrust = out_vel[:, 2] * g["thrust_scale"] + g["thrust_base"]
        thrust = np.maximum(thrust, g["thrust_min"])
        thrust = np.clip(thrust, 0.0, 65535.0)
        thrust = np.minimum(thrust, self.max_thrust)                           # RPYT commander cap (2026.08)
        yaw_err = _wrap180(g["yaw_target"] - log[:, 8])
        yawrate = -np.clip(g["yaw_kp"] * yaw_err, -g["yawrate_max"], g["yawrate_max"])  # cflib + = clockwise
        return np.column_stack([att_roll, -att_pitch, yawrate, thrust])

    def integral_features(self) -> np.ndarray:
        """(N, 4) integral terms ki * integ of the PIDs after the last ``act``: position z [m/s] and velocity x, y
        (body-yaw frame) [deg] and z [thrust / thrust_scale]. These are the obs-v2 features (runtime/obs.py);
        all zero after ``reset`` until the next ``act``."""
        ip = self.pid_pos.ki[2] * self.pid_pos.integ[:, 2]
        iv = self.pid_vel.ki * self.pid_vel.integ
        if self._fresh.any():           # reset but not yet acted: act() would zero these first
            ip = np.where(self._fresh, 0.0, ip)
            iv = np.where(self._fresh[:, None], 0.0, iv)
        return np.column_stack([ip, iv])


class TrackingExpert(PositionExpert):
    """MLP #2's teacher (plan-track.md "velocity feed-forward"): ``PositionExpert`` plus the marker velocity added to
    the position loop's velocity setpoint, ``v_sp = PID_pos(marker - drone) + v_marker``, before the velocity clamp
    (|v_xy| <= 1.1, |v_z| <= 1.1 m/s per axis, as the firmware's positionController limits its PID output).
    This is a laptop-side extension of the firmware cascade, NOT a firmware feature: at tag 2026.08 the firmware's
    positionController overwrites the setpoint velocity with the position-PID output in modeAbs, and ``pos_kff``
    multiplies the desired *position* (pid.c ``outFF = kff * desired``), so enabling ``pos_kff`` on the drone would not
    reproduce this teacher (docs/audit-track.md m2). It runs on the laptop and sends RPYT like PositionExpert.

    ``act(log (N, 13), target (N, 3) | (N, 6) [x, y, z, vx, vy, vz] takeoff frame)``: x/y velocity rotated into the
    body-yaw frame like the position error (positionController L205-209), z in the world frame. With a zero or absent
    target velocity the outputs are identical to ``PositionExpert`` (same PID updates in the same order; the clamp is
    applied to the same number). Below the takeoff guard height (``takeoff_z``) the x/y feed-forward is zeroed along
    with the x/y position error (vertical takeoff). ``integral_features()`` (obs v3) are this controller's integrator
    terms (they differ from PositionExpert's whenever the marker moves)."""

    def __init__(self, n: int, hz: float = 100.0, firmware: str = "2026.08", **gains):
        super().__init__(n, hz=hz, firmware=firmware, **gains)
        self.metadata["policy"] = "tracking_expert"
        self.metadata["task"] = "track"

    def act(self, log, target) -> np.ndarray:
        log = np.asarray(log, float)
        target = np.asarray(target, float)
        if target.shape[-1] == 6:
            target = np.broadcast_to(target, (self.n, 6))
            tvel = target[:, 3:6]
            target = target[:, 0:3]
        else:
            target = np.broadcast_to(target, (self.n, 3))
            tvel = np.zeros((self.n, 3))
        g = self.g
        yaw = np.radians(log[:, 8])
        c, s = np.cos(yaw), np.sin(yaw)
        px, py, pz = log[:, 0], log[:, 1], log[:, 2]
        vx, vy, vz = log[:, 3], log[:, 4], log[:, 5]
        pos_b = np.column_stack([px * c + py * s, -px * s + py * c, pz])
        vel_b = np.column_stack([vx * c + vy * s, -vx * s + vy * c, vz])
        if self._fresh.any():
            f = self._fresh
            self.pid_pos.reset(f, pos_b[f])
            self.pid_vel.reset(f, 0.0)
            self._fresh[:] = False
        tx, ty, tz = target[:, 0], target[:, 1], target[:, 2]
        tvx, tvy, tvz = tvel[:, 0], tvel[:, 1], tvel[:, 2]
        low = pz < (self.g["takeoff_z"] if self.g["takeoff_z"] is not None else -np.inf)
        if low.any():
            tx = np.where(low, px, tx)
            ty = np.where(low, py, ty)
            tvx = np.where(low, 0.0, tvx)
            tvy = np.where(low, 0.0, tvy)
        des = np.column_stack([tx * c + ty * s, -tx * s + ty * c, tz])
        ff = np.column_stack([tvx * c + tvy * s, -tvx * s + tvy * c, tvz])     # body-yaw x/y, world z
        out_pos = self.pid_pos.update(des, pos_b, np.zeros(3))                 # unclamped PID output ...
        if g.get("ff_after_clamp"):   # MLP 2.5: the correction keeps its full range on top of a fast marker
            lim2 = g["ff_vel_max"] * g["vel_max_overhead"]
            out_pos = np.clip(np.clip(out_pos, -self.lim_pos, self.lim_pos) + ff, -lim2, lim2)
        else:
            out_pos = np.clip(out_pos + ff, -self.lim_pos, self.lim_pos)       # ... + feed-forward, then the clamp
        out_vel = self.pid_vel.update(out_pos, vel_b, self.lim_vel)
        self.vel_sp = out_pos
        att_pitch = np.clip(-out_vel[:, 0], -g["rp_limit"], g["rp_limit"])
        att_roll = np.clip(-out_vel[:, 1], -g["rp_limit"], g["rp_limit"])
        thrust = out_vel[:, 2] * g["thrust_scale"] + g["thrust_base"]
        thrust = np.maximum(thrust, g["thrust_min"])
        thrust = np.clip(thrust, 0.0, 65535.0)
        thrust = np.minimum(thrust, self.max_thrust)
        yaw_err = _wrap180(g["yaw_target"] - log[:, 8])
        yawrate = -np.clip(g["yaw_kp"] * yaw_err, -g["yawrate_max"], g["yawrate_max"])
        return np.column_stack([att_roll, -att_pitch, yawrate, thrust])


__all__ = ["PositionExpert", "TrackingExpert", "DEFAULT_GAINS", "FIRMWARE_GAINS", "FIRMWARE_RPYT"]
