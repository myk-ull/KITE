"""Flow deck v2 + Kalman state estimate as seen by the firmware and the laptop (parameterised error model,
research.md §4.4; most numbers are ASSUMPTIONS calibrated to the ±10 cm hover reports of §4.3).

Frame: takeoff frame = world frame rotated by the takeoff heading psi0, origin at the takeoff spot (x, y), z =
height of the ToF sensor above the floor (CoM height - z_rest), like stateEstimate.x/y/z.

``estimator`` extra OFF: perfect estimate every tick (truth expressed in the takeoff frame) -> the controller sees
ground-truth attitude like the gpd+pycffirmware reference.
``estimator`` extra ON (updated at 100 Hz = Kalman PREDICT_RATE, held in between):
  psi_err  += b_psi dt                                      yaw unobservable with the Flow deck -> drifts
  n_v      : OU (tau = est_vel_tau), sigma = est_vel_sigma * max(1, h/0.5)  (x, y)
  b_v      : slow OU flow bias per axis (x, y), tau_b = est_vel_bias_tau (5-30 s), stationary sd
             est_vel_bias_sigma (0-8 mm/s at h <= 0.5 m), start drawn from its stationary distribution
             (est_vel_bias_{x,y}0 z-scores); enters with the same multiplier max(1, h/0.5) (flow measures an angular
             rate, so a pixel-rate bias is a velocity bias proportional to h)
  v_xy     = Rz(-(psi0 + psi_err)) (1 + s) v_true,xy + n_v + max(1, h/0.5) b_v ;  p_xy += v_xy dt
  (s = est_vel_scale ~ N(0, 3 %) clipped at +-8 %; b_psi = est_yaw_drift ~ N(0, 0.1 deg/s) clipped at +-0.25 deg/s.
  The bias term and the rebalanced est_vel_sigma are ASSUMPTIONS (2026-12-04, audit-ml M4) that keep the expected
  30 s hover drift unchanged; train/flow_drift.py prints the budget.)
  z        : ToF at 40 Hz, sigma(d) = 0.0025 (1 + exp(2.921 (d - 2.5))) * est_tof_scale (>= 3 mm),
             first-order smoothing tau 20 ms at 100 Hz; v_z = v_true,z + OU noise (est_vz_sigma)
             above TOF_MAX = 4 m (Flow deck v2 VL53L1x range) there is no ToF: z is dead-reckoned (z += v_z dt, so it
             drifts) and the x/y flow velocity is scaled by est z / true h (flow ~ v / h, converted with the estimate)
  rpy      = rpy_true + bias + OU noise (est_att_sigma, est_att_tau); yaw = psi - psi0 + psi_err
"""
from __future__ import annotations

import math

from numba import njit

from . import state as st
from ._rng import normal
from .params import (P_EST_ATT_SIGMA, P_EST_ATT_TAU, P_EST_PITCH_BIAS, P_EST_ROLL_BIAS, P_EST_TOF_SCALE,
                     P_EST_VB_SIGMA, P_EST_VB_TAU, P_EST_VEL_SCALE, P_EST_VEL_SIGMA, P_EST_VEL_TAU, P_EST_VZ_SIGMA,
                     P_EST_YAW_DRIFT, P_Z_REST)

EST_HZ = 100
TOF_EVERY = 25          # ticks (40 Hz at 1 kHz)
TOF_TAU = 0.02          # s, smoothing of the ToF height in the estimate (~20 ms lag)
TOF_MAX = 4.0           # m, beyond -> no ToF update


@njit(inline="always", cache=True)
def _wrap_pi(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


@njit(inline="always", cache=True)
def _true_rpy(s):
    qw = s[st.QUAT + 0]
    qx = s[st.QUAT + 1]
    qy = s[st.QUAT + 2]
    qz = s[st.QUAT + 3]
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sp = 2.0 * (qw * qy - qz * qx)
    if sp > 1.0:
        sp = 1.0
    elif sp < -1.0:
        sp = -1.0
    pitch = math.asin(sp)
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


@njit(cache=True)
def est_perfect(s, p):
    roll, pitch, yaw = _true_rpy(s)
    c = math.cos(s[st.PSI0])
    sn = math.sin(s[st.PSI0])
    dx = s[st.POS + 0] - s[st.P0 + 0]
    dy = s[st.POS + 1] - s[st.P0 + 1]
    s[st.EST_POS + 0] = c * dx + sn * dy
    s[st.EST_POS + 1] = -sn * dx + c * dy
    s[st.EST_POS + 2] = s[st.POS + 2] - p[P_Z_REST]
    vx = s[st.VEL + 0]
    vy = s[st.VEL + 1]
    s[st.EST_VEL + 0] = c * vx + sn * vy
    s[st.EST_VEL + 1] = -sn * vx + c * vy
    s[st.EST_VEL + 2] = s[st.VEL + 2]
    s[st.EST_RPY + 0] = roll
    s[st.EST_RPY + 1] = pitch
    s[st.EST_RPY + 2] = _wrap_pi(yaw - s[st.PSI0])


@njit(cache=True)
def est_update(s, p, R, i, dt_e, do_tof):
    """One 100 Hz update of the error model (see module docstring)."""
    roll, pitch, yaw = _true_rpy(s)
    h = s[st.POS + 2] - p[P_Z_REST]
    # yaw drift
    s[st.PSI_ERR] += p[P_EST_YAW_DRIFT] * dt_e
    # velocity noise (OU)
    tau = p[P_EST_VEL_TAU]
    a = math.exp(-dt_e / tau)
    b = math.sqrt(1.0 - a * a)
    hm = max(1.0, h / 0.5)
    sig = p[P_EST_VEL_SIGMA] * hm
    s[st.VN + 0] = a * s[st.VN + 0] + b * sig * normal(R, i)
    s[st.VN + 1] = a * s[st.VN + 1] + b * sig * normal(R, i)
    s[st.VN + 2] = a * s[st.VN + 2] + b * p[P_EST_VZ_SIGMA] * normal(R, i)
    # slow velocity bias (OU, before the height multiplier)
    ab = math.exp(-dt_e / p[P_EST_VB_TAU])
    bb = math.sqrt(1.0 - ab * ab) * p[P_EST_VB_SIGMA]
    s[st.VB + 0] = ab * s[st.VB + 0] + bb * normal(R, i)
    s[st.VB + 1] = ab * s[st.VB + 1] + bb * normal(R, i)
    ang = s[st.PSI0] + s[st.PSI_ERR]
    c = math.cos(ang)
    sn = math.sin(ang)
    sc = 1.0 + p[P_EST_VEL_SCALE]
    vx = s[st.VEL + 0] * sc
    vy = s[st.VEL + 1] * sc
    vex = c * vx + sn * vy + s[st.VN + 0] + hm * s[st.VB + 0]
    vey = -sn * vx + c * vy + s[st.VN + 1] + hm * s[st.VB + 1]
    if h >= TOF_MAX:
        # no ToF: the Kalman filter turns the measured flow (an angular rate, ~ v / h) into a velocity with its own
        # (dead-reckoned) height, so the x/y velocity is scaled by est_h / h (1 while the ToF works)
        hs = max(s[st.EST_POS + 2], 0.1) / h
        vex *= hs
        vey *= hs
    s[st.EST_VEL + 0] = vex
    s[st.EST_VEL + 1] = vey
    s[st.EST_VEL + 2] = s[st.VEL + 2] + s[st.VN + 2]
    s[st.EST_POS + 0] += vex * dt_e
    s[st.EST_POS + 1] += vey * dt_e
    # ToF height (40 Hz sample, held) and smoothing
    if do_tof and h < TOF_MAX:
        d = max(h, 0.0)
        sigma = 0.0025 * (1.0 + math.exp(2.921 * (d - 2.5))) * p[P_EST_TOF_SCALE]
        if sigma < 0.003:
            sigma = 0.003
        s[st.Z_TOF] = d + sigma * normal(R, i)
    if h < TOF_MAX:
        az = 1.0 - math.exp(-dt_e / TOF_TAU)
        s[st.EST_POS + 2] += az * (s[st.Z_TOF] - s[st.EST_POS + 2])
    else:
        # out of ToF range (zranger2.c drops the reading): the height is dead-reckoned from the vertical velocity
        # estimate (accelerometer) and drifts, instead of holding the last reading
        s[st.EST_POS + 2] += s[st.EST_VEL + 2] * dt_e
    # attitude (OU noise + bias)
    ta = p[P_EST_ATT_TAU]
    aa = math.exp(-dt_e / ta)
    ba = math.sqrt(1.0 - aa * aa) * p[P_EST_ATT_SIGMA]
    for k in range(3):
        s[st.ATTN + k] = aa * s[st.ATTN + k] + ba * normal(R, i)
    s[st.EST_RPY + 0] = roll + p[P_EST_ROLL_BIAS] + s[st.ATTN + 0]
    s[st.EST_RPY + 1] = pitch + p[P_EST_PITCH_BIAS] + s[st.ATTN + 1]
    s[st.EST_RPY + 2] = _wrap_pi(yaw - s[st.PSI0] + s[st.PSI_ERR] + s[st.ATTN + 2])
