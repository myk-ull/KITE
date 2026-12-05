"""Port of the Crazyflie 2.1+ stabiliser on the legacy RPYT setpoint path.

Firmware version is a run-time setting (``FIRMWARE_VERSIONS``, default ``DEFAULT_FIRMWARE`` = "2026.08", the latest
release, which is what cfclient flashes): it selects the legacy-commander thrust limits (MIN_THRUST, MAX_THRUST cap)
and the battery-compensation constants THRUST_MAX / THRUST_MIN. Everything else (controller_pid.c, pid.c,
attitude_pid_controller.c, power_distribution_quadrotor.c, supervisor.c, stabilizer.c) is identical between release
2026.08 and master 2231bbf (docs/audit.md MAJOR-3), and is ported from master.

Per 1 kHz tick (research.md §2.8):
  packet decode (crtp_commander_rpyt.c, §2.1) -> supervisor (state machine Flying / WarningLevelOut / Landed:
  watchdog 0.5 s level-out / 2 s lock, tumble, §2.2) -> gyro 2-pole LPF 80 Hz (§2.3) -> controller_pid (attitude PID
  + rate PID at 500 Hz, §2.4-2.5) -> legacy mixer with int16 r/2, p/2 (§2.6) -> battery compensation (Vbat LPF
  b = 0.01, cubic inverse) -> cap (shift all motors) -> PWM ratio (uint16) (§2.7).

Units/frames: setpoint roll/pitch deg (firmware *legacy* pitch = -theta, nose up positive), yaw rate deg/s in the
firmware sign (= -cflib yawrate), gyro deg/s body FLU, state attitude roll / -theta / yaw deg.
Firmware arithmetic is float32 in C; we use float64 (differences ~1e-7 relative) but keep every integer
truncation/saturation (int16 rate outputs, int16 r/2 p/2, int32 motor sums, uint16 PWM).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import state as st
from ._rng import normal
from .config import F_PWM_QUANT, F_SENSOR_NOISE, F_TUMBLE
from .params import P_GYRO_BIAS_X, P_GYRO_BIAS_Y, P_GYRO_BIAS_Z, P_GYRO_NOISE

# ---------------------------------------------------------------- constants (platform_defaults_cf2.h, 2.1+)
VMOTOR2THRUST = (-0.02476537915958403, 0.06523793527519485, -0.026792504967750107, 0.006776789303971145)
C0, C1, C2, C3 = VMOTOR2THRUST            # same 2.1+ cubic in 2025.12 .. master (also the PLANT model, dynamics.py)
THRUST2TORQUE = 0.0069928948992470565     # only used by the force/torque mixer, NOT by the legacy RPYT mixer

# Firmware versions (crazyflie-firmware tags; sources: release tarballs / raw.githubusercontent.com, docs/audit.md).
#   min_thrust : crtp_commander_rpyt.c MIN_THRUST (raw u16 below -> setpoint thrust 0 -> motors off, PIDs reset)
#   max_thrust : crtp_commander_rpyt.c cap (setpoint->thrust = fminf(raw, MAX_THRUST)); 65535 = no cap
#   thrust_max_n / thrust_min_n : platform_defaults_cf2.h THRUST_MAX / THRUST_MIN (CONFIG_CRAZYFLIE_21_PLUS,
#                  CONFIG_ENABLE_THRUST_BAT_COMPENSATED = y, the defaults): u16 -> N map of the battery compensation
FIRMWARE_VERSIONS = {
    # latest release (2026-08-20); identical constants in 2025.12.1 and 2026.04
    "2026.08": dict(min_thrust=1000, max_thrust=60000, thrust_max_n=0.12, thrust_min_n=0.012817578393224994,
                    note="latest release (2026-08-20); also 2025.12.1 and 2026.04"),
    # master after commit 0be18f4 "Fix thrust limits in RPYT commander (#1708)" (2026-09-15), checked at 2231bbf:
    # MIN_THRUST = (uint16)(THRUST_MIN/THRUST_MAX*UINT16_MAX) = 7000 (float32 and float64), setpoint->thrust = raw
    "master": dict(min_thrust=7000, max_thrust=65535, thrust_max_n=0.12, thrust_min_n=0.012817578393224994,
                   note="master >= 0be18f4 (2026-09-15), checked at 2231bbf (2026-12-02)"),
    # release 2025.12 (before the thrust-curve update of 2025.12.1)
    "2025.12": dict(min_thrust=1000, max_thrust=60000, thrust_max_n=0.1125, thrust_min_n=0.02,
                    note="release 2025.12 (THRUST_MAX 0.1125 N, THRUST_MIN 0.02 N)"),
}
FIRMWARE_ALIASES = {"2025.12.1": "2026.08", "2026.04": "2026.08"}
DEFAULT_FIRMWARE = "2026.08"
# kernel firmware-constant vector (float64), built by fw_consts()
FWC_MIN_THRUST, FWC_MAX_THRUST, FWC_THRUST_MAX_N, FWC_THRUST_MIN_N = range(4)
NFWC = 4


def resolve_firmware(version: str | None) -> str:
    """Canonical firmware name for ``version`` (None -> DEFAULT_FIRMWARE); raises ValueError if unknown."""
    v = DEFAULT_FIRMWARE if version is None else str(version).strip()
    v = FIRMWARE_ALIASES.get(v, v)
    if v not in FIRMWARE_VERSIONS:
        raise ValueError(f"unknown firmware version {version!r}; known: {sorted(FIRMWARE_VERSIONS)} "
                         f"(+ aliases {sorted(FIRMWARE_ALIASES)}). Firmware < 2025.12 has no 2.1+ thrust "
                         "compensation and is not supported.")
    return v


def firmware_info(version: str | None = None) -> dict:
    """Constants of a firmware version (dict with the canonical ``version`` name)."""
    v = resolve_firmware(version)
    return {"version": v, **FIRMWARE_VERSIONS[v]}


def fw_consts(version: str | None = None) -> np.ndarray:
    """Kernel constant vector [MIN_THRUST, MAX_THRUST cap, THRUST_MAX N, THRUST_MIN N] for ``version``."""
    if isinstance(version, np.ndarray):
        return np.ascontiguousarray(version, dtype=np.float64)
    d = FIRMWARE_VERSIONS[resolve_firmware(version)]
    return np.array([d["min_thrust"], d["max_thrust"], d["thrust_max_n"], d["thrust_min_n"]], dtype=np.float64)


# default-version constants (module level, for convenience / backwards compatibility)
THRUST_MAX = FIRMWARE_VERSIONS[DEFAULT_FIRMWARE]["thrust_max_n"]      # N per motor at thrust 65535
THRUST_MIN = FIRMWARE_VERSIONS[DEFAULT_FIRMWARE]["thrust_min_n"]      # N per motor; below -> motor off
MIN_THRUST = FIRMWARE_VERSIONS[DEFAULT_FIRMWARE]["min_thrust"]        # 1000 in release 2026.08
MAX_THRUST = FIRMWARE_VERSIONS[DEFAULT_FIRMWARE]["max_thrust"]        # 60000 in release 2026.08
MIN_THRUST_COMPENSATED = int(THRUST_MIN / THRUST_MAX * 65535.0)       # 7000 (master with bat. compensation)
MIN_THRUST_LEGACY = 1000
WDT_LEVEL_OUT = 0.5                       # s, COMMANDER_WDT_TIMEOUT_STABILIZE
WDT_SHUTDOWN = 2.0                        # s, COMMANDER_WDT_TIMEOUT_SHUTDOWN
IS_FLYING_HYST = 2.0                      # s, supervisor.c IS_FLYING_HYSTERESIS_THRESHOLD
# supervisor states (supervisor_state_machine.c), only the ones the legacy setpoint path can reach; the locked
# states (Locked / Crashed) are FW_LOCK != 0. GROUND = PreFlChecks*/ReadyToFly/Landed/Reset (auto-arming, motors
# allowed, no watchdog or tumble transitions).
SUP_GROUND, SUP_FLYING, SUP_LEVELOUT = 0, 1, 2
FLT32_MAX = 3.4028234663852886e38         # largest float cflib can pack with struct '<f'
ATT_DT = 0.002                            # attitude/rate PID period (500 Hz)
VBAT_LPF_B = 0.01                         # stabilizer.c batteryCompensation filter constant @ 1 kHz
FW_HZ = 1000

# PID gains (platform_defaults_cf2.h, §2.4): rows = att roll, att pitch, att yaw, rate roll, rate pitch, rate yaw;
# cols = kp, ki, kd, integral limit
DEFAULT_GAINS = np.array([
    [6.0, 3.0, 0.0, 20.0],
    [6.0, 3.0, 0.0, 20.0],
    [6.0, 1.0, 0.35, 360.0],
    [250.0, 500.0, 2.5, 33.3],
    [250.0, 500.0, 2.5, 33.3],
    [120.0, 16.7, 0.0, 166.7],
], dtype=np.float64)


def lpf2p_coeffs(fs: float, fc: float):
    """filter.c lpf2pSetCutoffFreq -> (b0, b1, b2, a1, a2)."""
    fr = fs / fc
    ohm = math.tan(math.pi / fr)
    c = 1.0 + 2.0 * math.cos(math.pi / 4.0) * ohm + ohm * ohm
    b0 = ohm * ohm / c
    return b0, 2 * b0, b0, 2.0 * (ohm * ohm - 1.0) / c, (1.0 - 2.0 * math.cos(math.pi / 4.0) * ohm + ohm * ohm) / c


GB0, GB1, GB2, GA1, GA2 = lpf2p_coeffs(1000.0, 80.0)   # gyro LPF 80 Hz @ 1 kHz


# ---------------------------------------------------------------- helpers
@njit(inline="always", cache=True)
def vmotor_to_thrust(v):
    return C0 + v * (C1 + v * (C2 + v * C3))


@njit(cache=True)
def thrust_to_vmotor(f):
    """motorsCompensateBatteryVoltage Cardano inversion (motors.c)."""
    p = -C2 / (3.0 * C3)
    r = C1 / (3.0 * C3)
    q = p * p * p + (C2 * C1 - 3.0 * C3 * (C0 - f)) / (6.0 * C3 * C3)
    s = math.sqrt(q * q + (r - p * p) ** 3)
    return np.cbrt(q + s) + np.cbrt(q - s) + p


@njit(inline="always", cache=True)
def wrap180(a):
    """Wrap to [-180, 180] (firmware capAngle). Same result as the firmware's while-loops for |a| <= 540 (one
    subtraction, bit-identical), closed form (fmod) beyond, so inf/huge inputs cannot hang the kernel
    (docs/audit.md MINOR-2). Non-finite input -> 0 (never propagates NaN/inf into the controller state)."""
    if -180.0 <= a <= 180.0:
        return a
    if 180.0 < a <= 540.0:
        return a - 360.0
    if -540.0 <= a < -180.0:
        return a + 360.0
    if not math.isfinite(a):
        return 0.0
    r = np.fmod(a + 180.0, 360.0)              # exact remainder (numba has no math.fmod)
    if r < 0.0:
        r += 360.0
    return r - 180.0


@njit(inline="always", cache=True)
def sat_int16(v):
    if v > 32767.0:
        return 32767.0
    if v < -32767.0:
        return -32767.0
    return float(int(v))  # C float->int16 conversion truncates toward zero


@njit(inline="always", cache=True)
def _pid(s, k, desired, measured, kp, ki, kd, ilim, dt, is_yaw):
    """pid.c pidUpdate: derivative on measurement, integral clamp, no output limit, no D filter."""
    e = desired - measured
    delta = -(measured - s[st.PID_PREV + k])
    if is_yaw:
        e = wrap180(e)
        delta = wrap180(delta)
    integ = s[st.PID_I + k] + e * dt
    if ilim != 0.0:
        if integ > ilim:
            integ = ilim
        elif integ < -ilim:
            integ = -ilim
    s[st.PID_I + k] = integ
    s[st.PID_PREV + k] = measured
    return kp * e + kd * delta / dt + ki * integ


@njit(inline="always", cache=True)
def reset_pids(s, roll, pitch_legacy, yaw):
    """attitudeControllerResetAllPID(rollActual, pitchActual, yawActual): attitude PIDs prevMeasured = actual,
    rate PIDs prevMeasured = 0, all integrators 0."""
    for k in range(6):
        s[st.PID_I + k] = 0.0
    s[st.PID_PREV + 0] = roll
    s[st.PID_PREV + 1] = pitch_legacy
    s[st.PID_PREV + 2] = yaw
    s[st.PID_PREV + 3] = 0.0
    s[st.PID_PREV + 4] = 0.0
    s[st.PID_PREV + 5] = 0.0


@njit(cache=True)
def decode_packet(s, roll, pitch_pkt, yaw_pkt, thrust_raw, t, fwc):
    """crtp_commander_rpyt.c legacy decode (default modes: roll/pitch absolute angle, yaw rate).
    ``pitch_pkt``/``yaw_pkt`` are the PACKET values (cflib already negated pitch). ``fwc``: fw_consts() vector."""
    if thrust_raw == 0.0:
        s[st.LOCKED] = 0.0
    if s[st.LOCKED] > 0.5 or thrust_raw < fwc[FWC_MIN_THRUST]:
        s[st.SP + 3] = 0.0
    else:
        s[st.SP + 3] = min(thrust_raw, fwc[FWC_MAX_THRUST])
    s[st.SP + 0] = roll
    s[st.SP + 1] = pitch_pkt           # setpoint->attitude.pitch = values->pitch (legacy frame)
    s[st.SP + 2] = -yaw_pkt            # "legacy rate input is inverted"
    s[st.T_RX] = t


@njit(cache=True)
def fw_tick(s, p, R, i, gains, flags, dt, fwc):
    """One 1 kHz stabiliser tick. Reads est attitude (s[EST_RPY]), true body rates, s[VTERM]; writes s[PWM].
    ``fwc``: firmware-version constants (fw_consts)."""
    t = s[st.T]
    tick = int(s[st.TICK] + 0.5)
    # ---- sensors: gyro (+noise/bias) -> 2-pole LPF 80 Hz
    for a in range(3):
        g = math.degrees(s[st.OMEGA + a])
        if flags[F_SENSOR_NOISE]:
            g += p[P_GYRO_BIAS_X + a] + p[P_GYRO_NOISE] * normal(R, i)
        d1 = s[st.GYRO_D + 2 * a]
        d2 = s[st.GYRO_D + 2 * a + 1]
        d0 = g - d1 * GA1 - d2 * GA2
        s[st.GYRO_F + a] = GB0 * d0 + GB1 * d1 + GB2 * d2
        s[st.GYRO_D + 2 * a + 1] = d1
        s[st.GYRO_D + 2 * a] = d0
    gx = s[st.GYRO_F + 0]
    gy = s[st.GYRO_F + 1]
    gz = s[st.GYRO_F + 2]
    # ---- state estimate (deg; legacy pitch)
    roll = math.degrees(s[st.EST_RPY + 0])
    pitch_l = -math.degrees(s[st.EST_RPY + 1])
    yaw = math.degrees(s[st.EST_RPY + 2])
    # ---- supervisor (supervisor.c / supervisor_state_machine.c, evaluated every tick; firmware: 25 Hz)
    sp_roll = s[st.SP + 0]
    sp_pitch = s[st.SP + 1]
    sp_yawrate = s[st.SP + 2]
    sp_thrust = s[st.SP + 3]
    s[st.LEVELOUT] = 0.0
    if s[st.FW_LOCK] == 0.0:
        # isFlyingCheck: a motor ran above idle (0) within the last 2 s (motor ratios of the previous tick)
        flying = s[st.T_MOTOR] >= 0.0 and (t - s[st.T_MOTOR]) < IS_FLYING_HYST - 1e-9
        wdt_warn = False
        wdt_timeout = False
        if s[st.T_RX] >= 0.0:
            age = t - s[st.T_RX]
            wdt_warn = age > WDT_LEVEL_OUT
            wdt_timeout = age > WDT_SHUTDOWN
        tumbled = False
        if flags[F_TUMBLE]:
            ax = s[st.ACC_SPEC + 0]
            ay = s[st.ACC_SPEC + 1]
            az = s[st.ACC_SPEC + 2]
            if abs(ax) < 0.1 and abs(ay) < 0.1 and abs(az) < 0.1:   # free fall resets the tumble timers
                s[st.TUMBLE_LOW] = 0.0
                s[st.TUMBLE_NEG] = 0.0
            else:
                s[st.TUMBLE_LOW] = s[st.TUMBLE_LOW] + dt if az < 0.5 else 0.0
                s[st.TUMBLE_NEG] = s[st.TUMBLE_NEG] + dt if az < -0.2 else 0.0
                tumbled = s[st.TUMBLE_LOW] > 1.0 or s[st.TUMBLE_NEG] > 0.1
        sup = s[st.SUP]
        if sup == SUP_GROUND:                       # transitionsReadyToFly / transitionsLanded
            if flying:
                sup = SUP_FLYING
        elif sup == SUP_FLYING:                     # transitionsFlying (first match wins)
            if wdt_timeout:
                s[st.FW_LOCK] = float(st.STATUS_WATCHDOG_LOCK)
            elif tumbled:
                s[st.FW_LOCK] = float(st.STATUS_TUMBLE_LOCK)
            elif wdt_warn:
                sup = SUP_LEVELOUT
            elif not flying:
                sup = SUP_GROUND                    # Landed: no watchdog -> lock transition (audit MINOR-3)
        else:                                       # transitionsWarningLevelOut
            if wdt_timeout:
                s[st.FW_LOCK] = float(st.STATUS_WATCHDOG_LOCK)
            elif tumbled:
                s[st.FW_LOCK] = float(st.STATUS_TUMBLE_LOCK)
            elif not wdt_warn:
                sup = SUP_FLYING
        s[st.SUP] = sup
        if sup == SUP_LEVELOUT and s[st.FW_LOCK] == 0.0:   # supervisorOverrideSetpoint, thrust kept
            s[st.LEVELOUT] = 1.0
            sp_roll = 0.0
            sp_pitch = 0.0
            sp_yawrate = 0.0
    # ---- controller_pid.c
    if tick % 2 == 0:
        yd = s[st.YAW_DES] + sp_yawrate * ATT_DT          # mode.yaw == modeVelocity
        s[st.YAW_DES] = wrap180(yd)
        s[st.ACT_THRUST] = sp_thrust                      # mode.z == modeDisable
        rr = _pid(s, 0, sp_roll, roll, gains[0, 0], gains[0, 1], gains[0, 2], gains[0, 3], ATT_DT, False)
        rp = _pid(s, 1, sp_pitch, pitch_l, gains[1, 0], gains[1, 1], gains[1, 2], gains[1, 3], ATT_DT, False)
        ry = _pid(s, 2, s[st.YAW_DES], yaw, gains[2, 0], gains[2, 1], gains[2, 2], gains[2, 3], ATT_DT, True)
        s[st.RATE_DES + 0] = rr
        s[st.RATE_DES + 1] = rp
        s[st.RATE_DES + 2] = ry
        cr = sat_int16(_pid(s, 3, rr, gx, gains[3, 0], gains[3, 1], gains[3, 2], gains[3, 3], ATT_DT, False))
        cp = sat_int16(_pid(s, 4, rp, -gy, gains[4, 0], gains[4, 1], gains[4, 2], gains[4, 3], ATT_DT, False))
        cy = sat_int16(_pid(s, 5, ry, gz, gains[5, 0], gains[5, 1], gains[5, 2], gains[5, 3], ATT_DT, False))
        s[st.CTRL + 0] = cr
        s[st.CTRL + 1] = cp
        s[st.CTRL + 2] = -cy                              # control->yaw = -control->yaw
    thrust = s[st.ACT_THRUST]
    s[st.CTRL_THRUST] = thrust
    if thrust == 0.0:
        s[st.CTRL + 0] = 0.0
        s[st.CTRL + 1] = 0.0
        s[st.CTRL + 2] = 0.0
        reset_pids(s, roll, pitch_l, yaw)
        s[st.YAW_DES] = yaw
    # ---- power_distribution_quadrotor.c legacy mixer
    r = float(int(s[st.CTRL + 0] / 2.0))
    pp = float(int(s[st.CTRL + 1] / 2.0))
    y = s[st.CTRL + 2]
    # ---- stabilizer.c batteryCompensation + motorsCompensateBatteryVoltage
    s[st.VF] += VBAT_LPF_B * (s[st.VTERM] - s[st.VF])
    vf = s[st.VF]
    hi = -1.0e30
    for m in range(4):
        if m == 0:
            u = thrust - r + pp + y
        elif m == 1:
            u = thrust - r - pp - y
        elif m == 2:
            u = thrust + r - pp + y
        else:
            u = thrust + r + pp - y
        u = float(int(u))                                  # int32 motorThrustUncapped
        pwm = 0.0
        if vf >= 2.0:
            f = u / 65535.0 * fwc[FWC_THRUST_MAX_N]
            if f >= fwc[FWC_THRUST_MIN_N]:
                pwm = float(int(65535.0 * thrust_to_vmotor(f) / vf))
        s[st.PWM + m] = pwm
        if pwm > hi:
            hi = pwm
    # ---- powerDistributionCap: shift all motors down so the highest is 65535, idle thrust 0
    red = hi - 65535.0 if hi > 65535.0 else 0.0
    locked = s[st.FW_LOCK] != 0.0
    for m in range(4):
        v = s[st.PWM + m] - red
        if v < 0.0 or locked:
            v = 0.0
        s[st.PWM + m] = v
        if v > 0.0:
            s[st.FLOWN] = 1.0
            s[st.T_MOTOR] = t


@njit(inline="always", cache=True)
def pwm_to_duty(pwm, quant):
    """motorsSetRatio: 16-bit ratio -> 8-bit hardware PWM (MOTORS_PWM_BITS = 8) when ``quant``.
    Timer: CCR = ratio >> 8, period ARR + 1 = 256 counts (MOTORS_PWM_PERIOD 255) -> duty = CCR / 256."""
    if quant:
        return float(int(pwm) >> 8) / 256.0
    return pwm / 65535.0


# ---------------------------------------------------------------- NumPy helpers (Python side)
def thrust_u16_to_newton(u16, firmware: str | None = None):
    """Battery-compensated firmware map: per-motor thrust [N] ~= u16/65535*THRUST_MAX (of ``firmware``)."""
    return np.asarray(u16, float) / 65535.0 * firmware_info(firmware)["thrust_max_n"]


def rpyt_thrust(raw_u16, firmware: str | None = None, min_thrust: int | None = None):
    """Legacy commander thrust handling (thrust lock released) of ``firmware``; ``min_thrust`` overrides it."""
    d = firmware_info(firmware)
    mt = d["min_thrust"] if min_thrust is None else min_thrust
    raw = np.asarray(raw_u16, float)
    return np.where(raw < mt, 0.0, np.minimum(raw, d["max_thrust"]))


def hover_thrust_u16(mass=0.0306, g=9.81, firmware: str | None = None):
    return mass * g / 4.0 / firmware_info(firmware)["thrust_max_n"] * 65535.0


__all__ = ["THRUST_MAX", "THRUST_MIN", "MIN_THRUST", "MAX_THRUST", "DEFAULT_GAINS", "fw_tick", "decode_packet",
           "thrust_to_vmotor", "vmotor_to_thrust", "pwm_to_duty", "F_PWM_QUANT", "FIRMWARE_VERSIONS",
           "DEFAULT_FIRMWARE", "resolve_firmware", "firmware_info", "fw_consts"]
