"""Student observation builder and action normalisation (numpy only; shared by training, cfsim, the cross-sim
harnesses and the real-drone script).

Input ``log`` (N, 13) = the cflib log values the laptop receives, in cflib log units (cfsim.state.OBS_FIELDS):
    0-2  stateEstimate.x/y/z      [m]    takeoff frame
    3-5  stateEstimate.vx/vy/vz   [m/s]  takeoff frame
    6-8  stateEstimate.roll/pitch/yaw [deg]  pitch = -theta (legacy sign: nose UP positive)
    9-11 gyro.x/y/z               [deg/s] body FLU
    12   pm.vbat                  [V]
``target`` (N, 3): target position in the takeoff frame [m].
``last_action`` (N, 4): the previously SENT send_setpoint(roll_deg, pitch_deg, yawrate_deg_s, thrust_u16) in cflib
units (``PREV_ACTION_RESET`` at an episode start = the (0, 0, 0, 0) unlock packet the deployment code sends first).

Features (OBS_DIM = 19, ``FEATURES``):
    target - pos (3) | vel (3) | roll, pitch FLU rad (pitch > 0 = nose down) (2) | sin yaw, cos yaw (2) |
    gyro rad/s (3) | z (1) | vbat - 3.8 (1) | previous action normalised with ``action_to_norm`` (4)

Obs spec v2 (``obs_version=2``, ``OBS_DIM_V2`` = 23, added 2026-12-04 by fix-sim-ml for audit-ml m5): the 19 v1
features followed by the integral terms of the expert's PID integrators (``INTEG_FEATURES``):
    ki_z * int(z_sp - z) dt [m/s] | ki_v * int(v_sp - v) dt for body-yaw x, y [deg] and z [thrust/1000]
They are a deterministic function of the telemetry history and the targets (the laptop computes them by running the
expert's PID update on the same log values, ``runtime.expert.PositionExpert.integral_features``), so they are not
privileged. ``runtime.mlp.MLPPolicy`` keeps that shadow controller itself; callers pass ``integ`` only when they build
features by hand (training). v1 stays the default, so ``build_obs(log, target, last_action)`` is unchanged.

Obs spec v3 (``obs_version=3``, ``OBS_DIM_V3`` = 26, added 2026-12-04 by impl-track-ml for MLP #2 "track",
plan-track.md): the 23 v2 features followed by the marker velocity ``tgt_vx, tgt_vy, tgt_vz`` [m/s] in the same frame
as dx, dy, dz (the takeoff frame: v1/v2 do NOT rotate dx, dy into the body frame, so neither does v3). ``integ`` comes
from ``runtime.expert.TrackingExpert`` (the v3 teacher), not PositionExpert. ``target`` may be (N, 3) = position (the
velocity is then 0) or (N, 6) = ``[x, y, z, vx, vy, vz]``; v1/v2 use only ``target[:, :3]``.

Action normalisation (``ACTION_SCALE``/``ACTION_OFFSET``): a in [-1, 1]^4 ->
    roll = 20 deg * a0, pitch = 20 deg * a1, yawrate = 90 deg/s * a2, thrust = 37500 + 22500 * a3 (15000 .. 60000).
"""
from __future__ import annotations

import numpy as np

OBS_SPEC_VERSION = 1
FEATURES = ("dx", "dy", "dz", "vx", "vy", "vz", "roll_rad", "pitch_rad", "sin_yaw", "cos_yaw",
            "gyro_x_rad", "gyro_y_rad", "gyro_z_rad", "z", "vbat_m3p8",
            "prev_roll_n", "prev_pitch_n", "prev_yawrate_n", "prev_thrust_n")
OBS_DIM = len(FEATURES)
INTEG_FEATURES = ("i_pos_z_mps", "i_vel_x_deg", "i_vel_y_deg", "i_vel_z_kthrust")
FEATURES_V2 = FEATURES + INTEG_FEATURES
OBS_DIM_V2 = len(FEATURES_V2)
TGT_VEL_FEATURES = ("tgt_vx", "tgt_vy", "tgt_vz")
FEATURES_V3 = FEATURES_V2 + TGT_VEL_FEATURES
OBS_DIM_V3 = len(FEATURES_V3)
OBS_VERSIONS = {1: FEATURES, 2: FEATURES_V2, 3: FEATURES_V3}
LOG_DIM = 13


def obs_dim(obs_version: int = 1) -> int:
    return len(OBS_VERSIONS[int(obs_version)])

ACTION_FIELDS = ("roll_deg", "pitch_deg", "yawrate_deg_s", "thrust_u16")
ACTION_SCALE = np.array([20.0, 20.0, 90.0, 22500.0])
ACTION_OFFSET = np.array([0.0, 0.0, 0.0, 37500.0])
ACTION_LOW = ACTION_OFFSET - ACTION_SCALE           # (-20, -20, -90, 15000)
ACTION_HIGH = ACTION_OFFSET + ACTION_SCALE          # (20, 20, 90, 60000)
PREV_ACTION_RESET = np.zeros(4)                     # the unlock packet send_setpoint(0, 0, 0, 0)

_D2R = np.pi / 180.0


def action_to_norm(action) -> np.ndarray:
    """cflib send_setpoint units (N, 4) -> normalised (N, 4) (not clipped)."""
    return (np.asarray(action, np.float64) - ACTION_OFFSET) / ACTION_SCALE


def norm_to_action(a) -> np.ndarray:
    """normalised (N, 4) -> cflib send_setpoint units (N, 4) (not clipped)."""
    return np.asarray(a, np.float64) * ACTION_SCALE + ACTION_OFFSET


def split_target(target, n: int):
    """(N, 3) or (N, 6) target (or broadcastable) -> (position (N, 3), velocity (N, 3)); velocity 0 for (.., 3)."""
    t = np.asarray(target, np.float64)
    if t.shape[-1] == 6:
        t = np.broadcast_to(t, (n, 6))
        return t[:, 0:3], t[:, 3:6]
    if t.shape[-1] != 3:
        raise ValueError(f"target must be (N, 3) or (N, 6), got {t.shape}")
    return np.broadcast_to(t, (n, 3)), np.zeros((n, 3))


def build_obs(log, target, last_action, obs_version: int = 1, integ=None) -> np.ndarray:
    """(N, 13) cflib log, (N, 3) or (N, 6) target, (N, 4) last sent action -> (N, obs_dim(obs_version)) float32
    features. ``obs_version`` 2 and 3 also need ``integ`` (N, 4): the expert integral terms (``INTEG_FEATURES``; for
    v3 those of ``TrackingExpert``). v1/v2 ignore a target velocity; v3 appends it (0 for an (N, 3) target)."""
    obs_version = int(obs_version)
    if obs_version not in OBS_VERSIONS:
        raise ValueError(f"unknown obs_version {obs_version}; known {sorted(OBS_VERSIONS)}")
    log = np.asarray(log, np.float64)
    if log.ndim == 1:
        log = log[None]
    n = log.shape[0]
    if log.shape[1] != LOG_DIM:
        raise ValueError(f"log must be (N, {LOG_DIM}), got {log.shape}")
    target, tvel = split_target(target, n)
    last_action = np.broadcast_to(np.asarray(last_action, np.float64), (n, 4))
    out = np.empty((n, obs_dim(obs_version)), np.float32)
    out[:, 0:3] = target - log[:, 0:3]
    out[:, 3:6] = log[:, 3:6]
    out[:, 6] = log[:, 6] * _D2R
    out[:, 7] = -log[:, 7] * _D2R                   # legacy stateEstimate.pitch = -theta -> FLU theta
    yaw = log[:, 8] * _D2R
    out[:, 8] = np.sin(yaw)
    out[:, 9] = np.cos(yaw)
    out[:, 10:13] = log[:, 9:12] * _D2R
    out[:, 13] = log[:, 2]
    out[:, 14] = log[:, 12] - 3.8
    out[:, 15:19] = action_to_norm(last_action)
    if obs_version >= 2:
        if integ is None:
            raise ValueError(f"obs_version {obs_version} needs integ (N, 4) (PositionExpert / TrackingExpert "
                             f".integral_features())")
        out[:, 19:23] = np.broadcast_to(np.asarray(integ, np.float64), (n, 4))
    if obs_version == 3:
        out[:, 23:26] = tvel
    return out


__all__ = ["OBS_SPEC_VERSION", "FEATURES", "OBS_DIM", "INTEG_FEATURES", "FEATURES_V2", "OBS_DIM_V2", "OBS_VERSIONS",
           "TGT_VEL_FEATURES", "FEATURES_V3", "OBS_DIM_V3", "split_target",
           "obs_dim", "LOG_DIM", "ACTION_FIELDS", "ACTION_SCALE", "ACTION_OFFSET",
           "ACTION_LOW", "ACTION_HIGH", "PREV_ACTION_RESET", "action_to_norm", "norm_to_action", "build_obs"]
