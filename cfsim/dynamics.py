"""6-DOF rigid body + 4 rotors (X configuration) for the Crazyflie 2.1+, per drone row (numba).

Model (research.md §1, symbols in docs/sim.md):
  plant thrust      f_ss,i = thrust_scale * mscale_i * max(0, cubic(duty_i * V_term))      (§1.4, 2.1+ cubic)
  rotor lag         w_i = sqrt(f_i), w_i += (1 - exp(-dt/tau)) (sqrt(f_ss,i) - w_i), tau_up / tau_down  (§1.5)
  ground effect     T_i = f_i / (1 - rho (R/(4 h_i))^2), h_i >= 0.02 m, gain <= 1.4, only if R22 > 0.5   (§1.8)
  forces (world)    m a = R [0, 0, sum T_i] + R F_drag,b + F_ext - m g e_z,
                    F_drag,b = -diag(Dx, Dy, Dz) R^T (v - v_air)                                        (§1.6)
  torques (body)    tau_x = a (-T1 - T2 + T3 + T4), tau_y = -a (T1 - T2 - T3 + T4),
                    tau_z = kappa (-f1 + f2 - f3 + f4) - J_r sum s_i dOmega_i/dt  (s = +1 CCW M1/M3)    (§1.2, §1.7)
                    J dw/dt = tau - w x (J w + h_r e_z),  h_r = J_r sum s_i Omega_i
  integrator        1 kHz, second order: v explicit + p trapezoidal (force held over the tick); explicit midpoint
                    (RK2) for omega; quaternion exponential map with the step-average rate            (§1.11)
  contacts          floor (landed clamp / crash), walls + ceiling (crash)
Motor order M1 front-right (+a,-a), M2 back-right (-a,-a), M3 back-left (-a,+a), M4 front-left (+a,+a).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import state as st
from .config import (F_CRASH, F_DRAG, F_FLOOR, F_GROUND_EFFECT, F_ROTOR_INERTIA, F_WALLS, R_BODY_R, R_CRASH_COS,
                     R_CRASH_VXY, R_CRASH_VZ, R_HEIGHT, R_TOP, R_XMAX, R_XMIN, R_YMAX, R_YMIN)
from .firmware import vmotor_to_thrust
from .params import (P_ARM, P_DRAG_X, P_DRAG_Y, P_DRAG_Z, P_G, P_GE_RHO, P_IXX, P_IYY, P_IZZ, P_KAPPA, P_KF_RPM,
                     P_MASS, P_MSCALE1, P_PROP_R, P_ROTOR_J, P_ROTOR_Z, P_TAU_DOWN, P_TAU_UP, P_THRUST_SCALE,
                     P_Z_REST)

RPM_TO_RADS = 2.0 * math.pi / 60.0
GE_H_MIN = 0.02
GE_GAIN_MAX = 1.4

# rotor x/y sign pattern and spin (s = +1 CCW seen from above -> body reaction torque -z)
RX = np.array([1.0, -1.0, -1.0, 1.0])
RY = np.array([-1.0, -1.0, 1.0, 1.0])
SPIN = np.array([1.0, -1.0, 1.0, -1.0])


@njit(inline="always", cache=True)
def plant_thrust(p, m, duty, vterm):
    """Steady-state thrust [N] of motor m at hardware duty ``duty`` and battery terminal voltage ``vterm``."""
    if duty <= 0.0:
        return 0.0
    f = vmotor_to_thrust(duty * vterm)
    if f < 0.0:
        f = 0.0
    return p[P_THRUST_SCALE] * p[P_MSCALE1 + m] * f


@njit(cache=True)
def physics_step(s, p, flags, room, air_vel, f_ext, dt):
    """Advance rigid body + rotors by dt using s[FSS] (steady-state thrust targets). Returns contact status code
    (0 = none) for this step."""
    if s[st.STATUS] != 0.0:
        return int(s[st.STATUS])
    m = p[P_MASS]
    g = p[P_G]
    a = p[P_ARM]
    qw = s[st.QUAT + 0]
    qx = s[st.QUAT + 1]
    qy = s[st.QUAT + 2]
    qz = s[st.QUAT + 3]
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)
    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    # ---- rotors: first-order lag on sqrt(thrust), asymmetric
    au = 1.0 - math.exp(-dt / p[P_TAU_UP])
    ad = 1.0 - math.exp(-dt / p[P_TAU_DOWN])
    inv_kf = 1.0 / math.sqrt(p[P_KF_RPM])
    h_r = 0.0
    dh_r = 0.0
    T1 = T2 = T3 = T4 = 0.0
    f1 = f2 = f3 = f4 = 0.0
    use_ge = flags[F_GROUND_EFFECT] and r22 > 0.5
    rho = p[P_GE_RHO]
    rp = p[P_PROP_R]
    rz = p[P_ROTOR_Z]
    spin = 1.0
    for k in range(4):
        wc = math.sqrt(max(s[st.FSS + k], 0.0))
        w = s[st.W + k]
        w_new = w + (au if wc > w else ad) * (wc - w)
        s[st.W + k] = w_new
        f = w_new * w_new
        # rotor speed (rad/s) for gyroscopic / reaction torques
        om_old = w * inv_kf * RPM_TO_RADS
        om_new = w_new * inv_kf * RPM_TO_RADS
        h_r += spin * om_new
        dh_r += spin * (om_new - om_old)
        spin = -spin
        T = f
        if use_ge:
            sx = 1.0 if (k == 0 or k == 3) else -1.0
            sy = -1.0 if (k == 0 or k == 1) else 1.0
            hz = s[st.POS + 2] + r20 * sx * a + r21 * sy * a + r22 * rz
            if hz < GE_H_MIN:
                hz = GE_H_MIN
            x = rp / (4.0 * hz)
            den = 1.0 - rho * x * x
            gain = GE_GAIN_MAX if den <= 1.0 / GE_GAIN_MAX else 1.0 / den
            T = f * gain
        s[st.FAPP + k] = T
        if k == 0:
            T1 = T
            f1 = f
        elif k == 1:
            T2 = T
            f2 = f
        elif k == 2:
            T3 = T
            f3 = f
        else:
            T4 = T
            f4 = f
    Jr = p[P_ROTOR_J] if flags[F_ROTOR_INERTIA] else 0.0
    h_r *= Jr
    dh_r *= Jr / dt
    Ttot = T1 + T2 + T3 + T4
    tx = a * (-T1 - T2 + T3 + T4)
    ty = -a * (T1 - T2 - T3 + T4)
    tz = p[P_KAPPA] * (-f1 + f2 - f3 + f4) - dh_r
    # ---- body-frame force: thrust + linear drag on air-relative velocity
    vx = s[st.VEL + 0]
    vy = s[st.VEL + 1]
    vz = s[st.VEL + 2]
    fbx = 0.0
    fby = 0.0
    fbz = Ttot
    if flags[F_DRAG]:
        rvx = vx - air_vel[0]
        rvy = vy - air_vel[1]
        rvz = vz - air_vel[2]
        vbx = r00 * rvx + r10 * rvy + r20 * rvz
        vby = r01 * rvx + r11 * rvy + r21 * rvz
        vbz = r02 * rvx + r12 * rvy + r22 * rvz
        fbx -= p[P_DRAG_X] * vbx
        fby -= p[P_DRAG_Y] * vby
        fbz -= p[P_DRAG_Z] * vbz
    fwx = r00 * fbx + r01 * fby + r02 * fbz + f_ext[0]
    fwy = r10 * fbx + r11 * fby + r12 * fbz + f_ext[1]
    fwz = r20 * fbx + r21 * fby + r22 * fbz + f_ext[2]
    ax = fwx / m
    ay = fwy / m
    az = fwz / m - g
    # ---- rotational dynamics (body frame)
    wx = s[st.OMEGA + 0]
    wy = s[st.OMEGA + 1]
    wz = s[st.OMEGA + 2]
    Ix = p[P_IXX]
    Iy = p[P_IYY]
    Iz = p[P_IZZ]
    # explicit midpoint (RK2) on J dw/dt = tau - w x (J w + h_r e_z), torque held over the step: second order,
    # so torque-free rotation no longer gains energy like explicit Euler did (docs/audit.md MINOR-8)
    Lx = Ix * wx
    Ly = Iy * wy
    Lz = Iz * wz + h_r
    cx = wy * Lz - wz * Ly
    cy = wz * Lx - wx * Lz
    cz = wx * Ly - wy * Lx
    hdt = 0.5 * dt
    wxh = wx + hdt * (tx - cx) / Ix
    wyh = wy + hdt * (ty - cy) / Iy
    wzh = wz + hdt * (tz - cz) / Iz
    Lx = Ix * wxh
    Ly = Iy * wyh
    Lz = Iz * wzh + h_r
    cx = wyh * Lz - wzh * Ly
    cy = wzh * Lx - wxh * Lz
    cz = wxh * Ly - wyh * Lx
    wx_n = wx + dt * (tx - cx) / Ix
    wy_n = wy + dt * (ty - cy) / Iy
    wz_n = wz + dt * (tz - cz) / Iz
    # ---- translation: v explicit, p trapezoidal (exact for the force held over the step; second order)
    vx_n = vx + dt * ax
    vy_n = vy + dt * ay
    vz_n = vz + dt * az
    px = s[st.POS + 0] + hdt * (vx + vx_n)
    py = s[st.POS + 1] + hdt * (vy + vy_n)
    pz = s[st.POS + 2] + hdt * (vz + vz_n)
    # quaternion exponential map with the step-average body rate (trapezoid -> second order in attitude)
    wax = 0.5 * (wx + wx_n)
    way = 0.5 * (wy + wy_n)
    waz = 0.5 * (wz + wz_n)
    wn = math.sqrt(wax * wax + way * way + waz * waz)
    if wn > 1e-12:
        half = 0.5 * wn * dt
        sh = math.sin(half) / wn
        dw = math.cos(half)
        dx = wax * sh
        dy = way * sh
        dz = waz * sh
        nw = qw * dw - qx * dx - qy * dy - qz * dz
        nx = qw * dx + qx * dw + qy * dz - qz * dy
        ny = qw * dy - qx * dz + qy * dw + qz * dx
        nz = qw * dz + qx * dy - qy * dx + qz * dw
        inv = 1.0 / math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
        qw = nw * inv
        qx = nx * inv
        qy = ny * inv
        qz = nz * inv
    # ---- floor contact
    status = 0
    landed = False
    z_rest = p[P_Z_REST]
    if flags[F_FLOOR] and pz < z_rest:
        # attitude after the step (for tilt at contact)
        cos_tilt = 1.0 - 2.0 * (qx * qx + qy * qy)
        if s[st.LANDED] < 0.5 and flags[F_CRASH]:
            if (-vz_n > room[R_CRASH_VZ] or math.sqrt(vx_n * vx_n + vy_n * vy_n) > room[R_CRASH_VXY]
                    or cos_tilt < room[R_CRASH_COS]):
                status = 1
        landed = True
        pz = z_rest
        vx_n = 0.0
        vy_n = 0.0
        vz_n = 0.0
        wx_n = 0.0
        wy_n = 0.0
        # level the attitude, keep heading (sits flat on its feet)
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        qw = math.cos(0.5 * yaw)
        qx = 0.0
        qy = 0.0
        qz = math.sin(0.5 * yaw)
        if Ttot * r22 < m * g:  # cannot spin up yaw while pressed on the floor by its weight (friction)
            wz_n = 0.0
    s[st.LANDED] = 1.0 if landed else 0.0
    # ---- walls / ceiling
    if flags[F_WALLS] and status == 0:
        br = room[R_BODY_R]
        if px < room[R_XMIN] + br or px > room[R_XMAX] - br or py < room[R_YMIN] + br or py > room[R_YMAX] - br:
            status = 2
        elif pz > room[R_HEIGHT] - room[R_TOP]:
            status = 3
    # ---- accelerometer (specific force, body frame, g units) from the realised acceleration
    if landed:
        awx = 0.0
        awy = 0.0
        awz = g
    else:
        awx = ax
        awy = ay
        awz = az + g
    s[st.ACC_SPEC + 0] = (r00 * awx + r10 * awy + r20 * awz) / 9.81
    s[st.ACC_SPEC + 1] = (r01 * awx + r11 * awy + r21 * awz) / 9.81
    s[st.ACC_SPEC + 2] = (r02 * awx + r12 * awy + r22 * awz) / 9.81
    # ---- write back
    s[st.POS + 0] = px
    s[st.POS + 1] = py
    s[st.POS + 2] = pz
    s[st.VEL + 0] = vx_n
    s[st.VEL + 1] = vy_n
    s[st.VEL + 2] = vz_n
    s[st.OMEGA + 0] = wx_n
    s[st.OMEGA + 1] = wy_n
    s[st.OMEGA + 2] = wz_n
    s[st.QUAT + 0] = qw
    s[st.QUAT + 1] = qx
    s[st.QUAT + 2] = qy
    s[st.QUAT + 3] = qz
    if status != 0 and flags[F_CRASH]:
        s[st.STATUS] = float(status)
        for k in range(3):
            s[st.VEL + k] = 0.0
            s[st.OMEGA + k] = 0.0
        for k in range(4):
            s[st.W + k] = 0.0
            s[st.FAPP + k] = 0.0
    return status


# ---------------------------------------------------------------- NumPy helpers
def quat_to_rpy(q):
    q = np.asarray(q, float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.stack([roll, pitch, yaw], axis=-1)


def rpy_to_quat(rpy):
    rpy = np.asarray(rpy, float)
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], axis=-1)


def quat_to_rotmat(q):
    q = np.asarray(q, float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
