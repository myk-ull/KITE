"""Crazyradio PA link model: setpoint uplink and telemetry (log) downlink, one dongle possibly shared by
several drones.

research.md §5: PC->CF->PC round trip ~4 ms (native Linux echo; 2.99 ms for 4 B, 4.77 ms for 28 B), i.e. ~2 ms
one way; residual loss after ARC retries low in a clean room; downlink rides on ACKs of the radio thread's
continuous polling; logs sampled on the CF at the 10 ms block period and sent with the next poll.

Model (per packet, per drone):
  uplink   delay = up_delay + |N(0, up_jitter)| + (k - 1) * radio_slot * U[0, 1]     loss p = up_loss
  downlink delay = down_delay + |N(0, down_jitter)| + k * radio_slot * U[0, 1]       loss p = down_loss
with k = ``radio_share`` = number of drones on ONE Crazyradio PA (``CFEnv(drones_on_dongle=...)``; user hardware:
one PA for two Crazyflie 2.1+ -> k = 2 even for single-drone training envs).
Nominal (k = 1): 1.5 ms + |N(0, 0.5 ms)| (mean 1.9 ms) each way -> ~3.8 ms round trip (+ the 1 kHz tick grid
on arrival), matching the cited ~4 ms; randomisation up to 8 ms (up) / 10 ms (down) base and 2 ms jitter keeps
the conservative case. cflib serialises all radio transactions on a dongle (one USB transfer + address switch per
packet), so a drone's setpoint waits behind up to k - 1 other transactions and its log data wait for its next
poll, which comes every ~k slots. ``radio_slot`` (default 1 ms, U[0.7, 2] ms) is an ASSUMPTION derived from the
~3-5 ms round trips of §5 (each round trip = PC->dongle USB + air + ACK + USB back; we attribute ~1 ms of exclusive
dongle time to each transaction). The link capacity is ~1/radio_slot packets/s shared by all drones;
``link_utilisation`` computes the load for a given command/log rate and the env adds the overload fraction to both
loss probabilities (packets that cannot be served are effectively dropped since cflib keeps only the newest
setpoint per drone).
The firmware holds the last received setpoint (queue length 1) and applies the 0.5 s / 2 s watchdog (firmware.py).
Packets arriving out of order are discarded by sequence number (the CF would apply the stale one, but at 100 Hz
with ~2 ms latency reordering needs > 10 ms jitter and is negligible).
"""
from __future__ import annotations

import math

from numba import njit

from . import state as st
from ._rng import normal, uniform
from .firmware import FLT32_MAX, decode_packet
from .params import (P_DOWN_DELAY, P_DOWN_JITTER, P_DOWN_LOSS, P_RADIO_SHARE, P_RADIO_SLOT, P_UP_DELAY, P_UP_JITTER,
                     P_UP_LOSS)


def link_utilisation(n_drones: int, cmd_hz: float, log_hz: float = 100.0, slot: float = 0.001) -> float:
    """Fraction of one Crazyradio PA's transaction capacity used by n drones each sending setpoints at cmd_hz and
    receiving log packets at log_hz (each log packet needs one poll transaction)."""
    return n_drones * (cmd_hz + log_hz) * slot


@njit(cache=True)
def uplink_send(s, p, R, i, roll, pitch, yawrate, thrust, t, radio_on):
    """Laptop calls cflib send_setpoint(roll, pitch, yawrate, thrust) at time t (cflib-caller units).
    cflib packs (roll, -pitch, yawrate, uint16 thrust). Values must not be NaN (core.drone_ticks treats a row with
    any NaN as "no packet"). Thrust is clamped to [0, 65535] and truncated (int), the angles to the float32 range
    (+-FLT32_MAX, so inf cannot enter the firmware) -- cflib itself would raise; see cfsim.deploy."""
    seq = s[st.UP_SEQ_SENT] + 1.0
    s[st.UP_SEQ_SENT] = seq
    delay = 0.0
    if radio_on:
        if uniform(R, i) < p[P_UP_LOSS]:
            return
        delay = p[P_UP_DELAY] + abs(normal(R, i)) * p[P_UP_JITTER] \
            + (p[P_RADIO_SHARE] - 1.0) * p[P_RADIO_SLOT] * uniform(R, i)
    th = thrust
    if th < 0.0:
        th = 0.0
    if th > 65535.0:
        th = 65535.0
    th = float(int(th))  # struct.pack('<H') of an int
    roll = min(max(roll, -FLT32_MAX), FLT32_MAX)
    pitch = min(max(pitch, -FLT32_MAX), FLT32_MAX)
    yawrate = min(max(yawrate, -FLT32_MAX), FLT32_MAX)
    # free slot (or the oldest one)
    best = 0
    best_t = 1e300
    for k in range(st.UP_SLOTS):
        a = s[st.UP + k * st.UP_W]
        if a < 0.0:
            best = k
            break
        if a < best_t:
            best_t = a
            best = k
    b = st.UP + best * st.UP_W
    s[b + 0] = t + delay
    s[b + 1] = roll
    s[b + 2] = -pitch
    s[b + 3] = yawrate
    s[b + 4] = th
    s[b + 5] = seq


@njit(cache=True)
def uplink_receive(s, t, fwc):
    """Deliver every packet that has arrived by time t, in sequence order."""
    for _ in range(st.UP_SLOTS):
        kmin = -1
        smin = 1e300
        for k in range(st.UP_SLOTS):
            b = st.UP + k * st.UP_W
            if s[b] >= 0.0 and s[b] <= t + 1e-9 and s[b + 5] < smin:
                smin = s[b + 5]
                kmin = k
        if kmin < 0:
            return
        b = st.UP + kmin * st.UP_W
        if s[b + 5] > s[st.UP_SEQ_APPLIED]:
            decode_packet(s, s[b + 1], s[b + 2], s[b + 3], s[b + 4], t, fwc)
            s[st.UP_SEQ_APPLIED] = s[b + 5]
        s[b] = -1.0


@njit(cache=True)
def downlink_sample(s, p, R, i, t, radio_on):
    """CF log timer fires: sample stateEstimate / gyro / vbat (cflib log units) and send it to the laptop."""
    delay = 0.0
    if radio_on:
        if uniform(R, i) < p[P_DOWN_LOSS]:
            return
        delay = p[P_DOWN_DELAY] + abs(normal(R, i)) * p[P_DOWN_JITTER] \
            + p[P_RADIO_SHARE] * p[P_RADIO_SLOT] * uniform(R, i)
    best = 0
    best_t = 1e300
    for k in range(st.DN_SLOTS):
        a = s[st.DN + k * st.DN_W]
        if a < 0.0:
            best = k
            break
        if a < best_t:
            best_t = a
            best = k
    b = st.DN + best * st.DN_W
    s[b + 0] = t + delay
    s[b + 1] = t
    o = b + 2
    for k in range(3):
        s[o + k] = s[st.EST_POS + k]
        s[o + 3 + k] = s[st.EST_VEL + k]
        s[o + 9 + k] = s[st.GYRO_F + k]
    s[o + 6] = math.degrees(s[st.EST_RPY + 0])
    s[o + 7] = -math.degrees(s[st.EST_RPY + 1])      # stateEstimate.pitch = -theta (legacy CF2 frame)
    s[o + 8] = math.degrees(s[st.EST_RPY + 2])
    s[o + 12] = s[st.VTERM]


@njit(cache=True)
def downlink_receive(s, t):
    for k in range(st.DN_SLOTS):
        b = st.DN + k * st.DN_W
        if s[b] >= 0.0 and s[b] <= t + 1e-9:
            if s[b + 1] > s[st.OBS_T]:
                s[st.OBS_T] = s[b + 1]
                s[st.OBS_RX] = s[b]
                for j in range(st.NOBS):
                    s[st.OBS + j] = s[b + 2 + j]
            s[b] = -1.0
