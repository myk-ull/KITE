"""1S 250 mAh LiPo model (research.md §6).

  OCV(SoC)  piecewise linear through the firmware SoC table (pm_stm32f4.c) + (1.0, 4.20 V), + per-drone offset
  P_motors  = k_P * sum f_i            (k_P = 24 W/N / eta, eta = 1.1 for 2.1+ props; [BZ-PWM] fit)
  I         = I_idle + P_motors / V
  V         = OCV - R_int I  ->  V^2 - (OCV - R I_idle) V + R P = 0  (larger root; overload -> V = B/2)
  SoC      -= I dt / (3600 C)
``battery`` extra OFF: V = bat_v_fixed, no drain (SoC frozen).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import state as st
from .params import P_BAT_CAP, P_BAT_I_IDLE, P_BAT_KP, P_BAT_OCV_OFF, P_BAT_R, P_BAT_V_FIXED

OCV_SOC = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
OCV_V = np.array([3.00, 3.78, 3.83, 3.87, 3.89, 3.92, 3.96, 4.00, 4.04, 4.10, 4.20])
LOW_VOLTAGE = 3.2      # DEFAULT_BAT_LOW_VOLTAGE
CRITICAL_VOLTAGE = 3.0


@njit(inline="always", cache=True)
def ocv(soc, offset):
    if soc <= 0.0:
        return OCV_V[0] + offset
    if soc >= 1.0:
        return OCV_V[10] + offset
    k = int(soc * 10.0)
    if k > 9:
        k = 9
    fr = (soc - OCV_SOC[k]) * 10.0
    return OCV_V[k] + fr * (OCV_V[k + 1] - OCV_V[k]) + offset


@njit(inline="always", cache=True)
def terminal_voltage(soc, p, p_motor):
    e = ocv(soc, p[P_BAT_OCV_OFF])
    r = p[P_BAT_R]
    b = e - r * p[P_BAT_I_IDLE]
    disc = b * b - 4.0 * r * p_motor
    if disc < 0.0:
        return 0.5 * b
    return 0.5 * (b + math.sqrt(disc))


@njit(cache=True)
def battery_step(s, p, on, dt):
    if not on:
        s[st.VTERM] = p[P_BAT_V_FIXED]
        s[st.IBAT] = 0.0
        return
    ftot = s[st.W + 0] ** 2 + s[st.W + 1] ** 2 + s[st.W + 2] ** 2 + s[st.W + 3] ** 2
    pm = p[P_BAT_KP] * ftot
    v = terminal_voltage(s[st.SOC], p, pm)
    i_bat = p[P_BAT_I_IDLE] + pm / max(v, 0.5)
    soc = s[st.SOC] - i_bat * dt / (3600.0 * p[P_BAT_CAP])
    s[st.SOC] = soc if soc > 0.0 else 0.0
    s[st.VTERM] = v
    s[st.IBAT] = i_bat


def ocv_np(soc, offset=0.0):
    return np.interp(soc, OCV_SOC, OCV_V) + offset
