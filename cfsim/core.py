"""Batched simulation kernel: radio -> firmware -> motors -> rigid body -> battery -> estimator -> telemetry,
one 1 kHz tick at a time, for a flat batch of drones (numba, prange over drones).

Drones are independent inside the kernel; everything shared between drones of one world (room draft field,
downwash from other drones) enters as per-drone inputs held over one command period (``air_vel``, ``f_ext``),
so a multi-drone world (attacker + interceptor in one room) is just a batch with a ``world_id`` per drone.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import state as st
from .battery import battery_step, terminal_voltage
from .config import F_BATTERY, F_ESTIMATOR, F_PWM_QUANT, F_RADIO
from .dynamics import physics_step, plant_thrust, quat_to_rotmat, rpy_to_quat
from .estimator import est_perfect, est_update
from .firmware import fw_consts, fw_tick, pwm_to_duty, reset_pids
from .params import (P_BAT_KP, P_BAT_V_FIXED, P_EST_VB_SIGMA, P_EST_VB_X0, P_EST_VB_Y0, P_LOG_PHASE, P_SOC0,
                     P_Z_REST)
from .radio import downlink_receive, downlink_sample, uplink_receive, uplink_send

DT = 0.001                 # physics + firmware tick [s]
TICK_HZ = 1000
EST_EVERY = 10             # estimator update every 10 ticks (100 Hz)
LOG_EVERY = 10             # log block period 10 ms (cflib max 100 Hz)
MODE_SETPOINT = 0          # cflib legacy setpoint through the firmware port
MODE_MOTOR = 1             # direct per-motor thrust command [N] (comparison level 1)


@njit(cache=True)
def drone_ticks(s, p, R, i, gains, room, flags, air, fext, mode, cmd, send, nticks, fwc):
    dt = DT
    if mode == MODE_SETPOINT and send:
        # a row with ANY NaN = no packet sent this period (NaN must never reach the firmware/PID state)
        if not (math.isnan(cmd[0]) or math.isnan(cmd[1]) or math.isnan(cmd[2]) or math.isnan(cmd[3])):
            uplink_send(s, p, R, i, cmd[0], cmd[1], cmd[2], cmd[3], s[st.T], flags[F_RADIO])
    quant = flags[F_PWM_QUANT]
    log_phase = int(p[P_LOG_PHASE] + 0.5)
    for _ in range(nticks):
        t = s[st.T]
        if s[st.STATUS] == 0.0:
            if mode == MODE_SETPOINT:
                uplink_receive(s, t, fwc)
                fw_tick(s, p, R, i, gains, flags, dt, fwc)
                for m in range(4):
                    s[st.FSS + m] = plant_thrust(p, m, pwm_to_duty(s[st.PWM + m], quant), s[st.VTERM])
            else:
                for m in range(4):
                    s[st.FSS + m] = max(cmd[m], 0.0)
            physics_step(s, p, flags, room, air, fext, dt)
            battery_step(s, p, flags[F_BATTERY], dt)
        tick = int(s[st.TICK] + 0.5) + 1
        s[st.TICK] = float(tick)
        s[st.T] = tick * dt
        if flags[F_ESTIMATOR]:
            if tick % EST_EVERY == 0:
                est_update(s, p, R, i, EST_EVERY * dt, (tick % 25) < EST_EVERY)
        else:
            est_perfect(s, p)
        if mode == MODE_SETPOINT:
            if (tick + log_phase) % LOG_EVERY == 0:
                downlink_sample(s, p, R, i, s[st.T], flags[F_RADIO])
            downlink_receive(s, s[st.T])


@njit(parallel=True, cache=True)
def run_ticks_par(S, P, R, gains, room, flags, air, fext, mode, cmd, send, nticks, fwc, active):
    for i in prange(S.shape[0]):
        if active[i]:
            drone_ticks(S[i], P[i], R, i, gains, room, flags, air[i], fext[i], mode, cmd[i], send, nticks, fwc)


@njit(cache=True)
def run_ticks_ser(S, P, R, gains, room, flags, air, fext, mode, cmd, send, nticks, fwc, active):
    for i in range(S.shape[0]):
        if active[i]:
            drone_ticks(S[i], P[i], R, i, gains, room, flags, air[i], fext[i], mode, cmd[i], send, nticks, fwc)


PAR_MIN_N = 64


def run_ticks(S, P, R, gains, room, flags, air, fext, mode, cmd, send, nticks, firmware, active,
              parallel=None):
    """Advance every active drone by ``nticks`` 1 kHz ticks. ``send``: the laptop sends ``cmd`` (cflib units) at the
    start of this call (setpoint mode; a row containing NaN = no packet). ``firmware``: version name
    (firmware.FIRMWARE_VERSIONS, None = default) or a prebuilt ``firmware.fw_consts`` vector. Arrays are modified
    in place."""
    if parallel is None:
        parallel = S.shape[0] >= PAR_MIN_N
    fwc = firmware if isinstance(firmware, np.ndarray) else fw_consts(firmware)
    fn = run_ticks_par if parallel else run_ticks_ser
    fn(S, P, R, gains, room, flags, air, fext, int(mode), cmd, bool(send), int(nticks), fwc, active)


# ---------------------------------------------------------------- initial state (NumPy)
@njit(cache=True)
def _reset_pids_rows(S):
    for i in range(S.shape[0]):
        s = S[i]
        reset_pids(s, math.degrees(s[st.EST_RPY + 0]), -math.degrees(s[st.EST_RPY + 1]),
                   math.degrees(s[st.EST_RPY + 2]))
        s[st.YAW_DES] = math.degrees(s[st.EST_RPY + 2])


@njit(cache=True)
def _vterm_rows(S, P, battery_on):
    for i in range(S.shape[0]):
        s = S[i]
        p = P[i]
        if battery_on:
            ftot = s[st.W] ** 2 + s[st.W + 1] ** 2 + s[st.W + 2] ** 2 + s[st.W + 3] ** 2
            s[st.VTERM] = terminal_voltage(s[st.SOC], p, p[P_BAT_KP] * ftot)
        else:
            s[st.VTERM] = p[P_BAT_V_FIXED]
        s[st.VF] = s[st.VTERM]


@njit(cache=True)
def _est_rows(S, P):
    for i in range(S.shape[0]):
        est_perfect(S[i], P[i])


def init_state(P: np.ndarray, pos, vel=None, rpy=None, omega=None, motor_thrust=None, landed=None,
               unlocked=True, sp_thrust=0.0, p0=None, psi0=None, soc=None, flags=None) -> np.ndarray:
    """Build state rows (k, NS) for the k parameter rows ``P``.

    pos/vel world (k,3); rpy (k,3) rad; omega body (k,3); motor_thrust (k,4) N per motor (rotor state);
    unlocked: emulate the 0-thrust unlock packet (thrustLocked = False, PIDs reset, yaw setpoint = current yaw);
    sp_thrust: initial held setpoint thrust (u16, e.g. hover for air spawns); p0/psi0: takeoff spot / heading of the
    estimator frame (default: below the spawn point, spawn heading); soc: initial charge (default P[:, soc0])."""
    k = P.shape[0]
    z3 = np.zeros((k, 3))
    pos = np.asarray(pos, float).reshape(k, 3)
    vel = z3 if vel is None else np.asarray(vel, float).reshape(k, 3)
    rpy = z3 if rpy is None else np.asarray(rpy, float).reshape(k, 3)
    omega = z3 if omega is None else np.asarray(omega, float).reshape(k, 3)
    mt = np.zeros((k, 4)) if motor_thrust is None else np.broadcast_to(np.asarray(motor_thrust, float), (k, 4))
    S = np.zeros((k, st.NS))
    S[:, st.POS:st.POS + 3] = pos
    S[:, st.VEL:st.VEL + 3] = vel
    q = rpy_to_quat(rpy)
    S[:, st.QUAT:st.QUAT + 4] = q
    S[:, st.OMEGA:st.OMEGA + 3] = omega
    mt = np.clip(mt, 0, None)
    S[:, st.W:st.W + 4] = np.sqrt(mt)
    S[:, st.FSS:st.FSS + 4] = mt
    S[:, st.FAPP:st.FAPP + 4] = mt
    Rm = quat_to_rotmat(q)
    S[:, st.ACC_SPEC:st.ACC_SPEC + 3] = Rm[:, 2, :]            # R^T e_z: 1 g along world up
    z_rest = P[:, P_Z_REST]
    if landed is None:
        landed = pos[:, 2] <= z_rest + 1e-9
    S[:, st.LANDED] = np.asarray(landed, float)
    S[:, st.SOC] = P[:, P_SOC0] if soc is None else soc
    battery_on = True if flags is None else bool(flags[F_BATTERY])
    _vterm_rows(S, P, battery_on)
    # estimator frame
    if p0 is None:
        p0 = np.column_stack([pos[:, 0], pos[:, 1], z_rest])
    S[:, st.P0:st.P0 + 3] = p0
    S[:, st.PSI0] = rpy[:, 2] if psi0 is None else psi0
    _est_rows(S, P)
    S[:, st.Z_TOF] = S[:, st.EST_POS + 2]
    # slow Flow velocity bias: start of the episode drawn by sample_params (z-scores x sigma -> stationary start)
    S[:, st.VB] = P[:, P_EST_VB_X0] * P[:, P_EST_VB_SIGMA]
    S[:, st.VB + 1] = P[:, P_EST_VB_Y0] * P[:, P_EST_VB_SIGMA]
    # firmware / commander
    S[:, st.T_RX] = 0.0 if unlocked else -1.0
    S[:, st.LOCKED] = 0.0 if unlocked else 1.0
    S[:, st.SUP] = 0.0                 # supervisor: on the ground / ready to fly until a motor runs
    S[:, st.T_MOTOR] = -1.0
    S[:, st.SP + 3] = sp_thrust if unlocked else 0.0
    _reset_pids_rows(S)
    S[:, st.UP:st.UP + st.UP_SLOTS * st.UP_W:st.UP_W] = -1.0
    S[:, st.DN:st.DN + st.DN_SLOTS * st.DN_W:st.DN_W] = -1.0
    # initial telemetry (what the laptop has right after connecting)
    o = st.OBS
    S[:, o:o + 3] = S[:, st.EST_POS:st.EST_POS + 3]
    S[:, o + 3:o + 6] = S[:, st.EST_VEL:st.EST_VEL + 3]
    S[:, o + 6] = np.degrees(S[:, st.EST_RPY])
    S[:, o + 7] = -np.degrees(S[:, st.EST_RPY + 1])
    S[:, o + 8] = np.degrees(S[:, st.EST_RPY + 2])
    S[:, o + 9:o + 12] = np.degrees(omega)
    S[:, o + 12] = S[:, st.VTERM]
    return S
